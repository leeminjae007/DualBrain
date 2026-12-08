from contextlib import nullcontext
import json
import math

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from src.data.datasets.pretraining_dataset import make_pretraining_loader
from src.data.datasets.registry import get_dataset_spec
from src.model import EEGEncoder, FinetuneModel, PretrainModel, SleepModel
from src.modules.loss import downstream_loss, reconstruction_loss
from src.modules.masking import gather_targets, make_masks
from src.training.checkpoint import load_checkpoint, rng_state, save_checkpoint
from src.training.metrics import metrics
from src.training.runtime import ROOT, SEED, setup
from src.training.scheduler import GroupCosineScheduler


def autocast(device):
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def append_record(path, record):
    with path.open("a") as output:
        output.write(json.dumps(record) + "\n")


def collect_rng(device, world):
    state = rng_state(device)
    if world == 1:
        return [state]
    states = [None] * world
    dist.all_gather_object(states, state)
    return states


def run_pretrain(config, args):
    config["seed"] = SEED
    device, rank, world = setup(args.device, args.distributed, benchmark=True)
    data = config["data"]
    optimization = config["optimization"]
    output = ROOT / config["runtime"]["output"]
    output.mkdir(parents=True, exist_ok=True)
    batch_size = optimization["batch_size_per_gpu"]
    workers = data["num_workers"]
    accumulation = optimization["gradient_accumulation_steps"]
    dataset, loader, sampler = make_pretraining_loader(
        dataset_dir=data["dataset_dir"], batch_size=batch_size,
        pin_mem=data["pin_memory"], num_workers=workers, world_size=world, rank=rank,
        seed=config["seed"], drop_last=True, channels=len(data["channel_names"]),
        num_patches=data["num_patches"], patch_samples=config["patch_encoder"]["patch_samples"])
    model = PretrainModel(config, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=optimization["base_learning_rate"],
                                  betas=tuple(optimization["adam_betas"]), eps=optimization["adam_epsilon"],
                                  weight_decay=optimization["weight_decay"])
    microbatches = len(loader) // accumulation * accumulation
    updates = microbatches // accumulation
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=optimization["epochs"] * updates, eta_min=optimization["min_learning_rate"])
    start = 0
    step = 0
    torch.manual_seed(SEED + rank)
    if args.resume:
        start, extra = load_checkpoint(ROOT / args.resume, model, optimizer, scheduler, device, rank,
                                       expected_masking=config["masking"])
        step = extra["step"]
    backbone = model.backbone
    decoder = model.decoder
    if args.distributed:
        backbone = DistributedDataParallel(backbone, device_ids=[device.index])
        decoder = DistributedDataParallel(decoder, device_ids=[device.index])
    for epoch in range(start, optimization["epochs"]):
        sampler.set_epoch(epoch)
        loader.generator.manual_seed(config["seed"] + epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        for index, (signals, _) in enumerate(loader):
            if index == microbatches:
                break
            signals = signals.to(device, non_blocking=True) / data["value_scale"]
            update = (index + 1) % accumulation == 0
            encoder_sync = nullcontext()
            decoder_sync = nullcontext()
            if args.distributed and not update:
                encoder_sync = backbone.no_sync()
                decoder_sync = decoder.no_sync()
            masks = make_masks(signals.shape[0], signals.shape[1], data["num_patches"],
                               config["masking"], device, model.mask_coordinates)
            coordinates = model.backbone.default_channel_coordinates[None].expand(signals.shape[0], -1, -1)
            valid = torch.ones(signals.shape[:2], dtype=torch.bool, device=device)
            with encoder_sync, decoder_sync:
                with autocast(device):
                    context = backbone(signals, coordinates, valid, masks["context_mask"])
                    with torch.no_grad():
                        target_grid = signals.unfold(-1, model.patch_samples, model.patch_samples)
                        target = gather_targets(target_grid, masks["target_blocks"])
                    prediction = decoder(context, masks)
                    loss = reconstruction_loss(prediction, target, masks["target_token_valid"],
                                               config["mae"]["smooth_l1_beta"])
                (loss / accumulation).backward()
            if update:
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), optimization["gradient_clip_norm"],
                                                      error_if_nonfinite=True)
                learning_rate = optimizer.param_groups[0]["lr"]
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if rank == 0 and (step == 1 or step % config["runtime"]["log_every_steps"] == 0):
                    append_record(output / "metrics.jsonl", {"epoch": epoch + 1, "step": step,
                                  "loss": float(loss), "lr_used": learning_rate, "pre_clip_norm": float(norm),
                                  "clipped": float(norm) > optimization["gradient_clip_norm"]})
        states = collect_rng(device, world)
        if rank == 0:
            extra = {"step": step}
            save_checkpoint(output / "last.pth", model, optimizer, scheduler, epoch + 1, config, states, extra)
            if (epoch + 1) % config["runtime"]["save_every_epochs"] == 0:
                path = output / f"checkpoint-epoch-{epoch + 1:04d}.pth"
                save_checkpoint(path, model, optimizer, scheduler, epoch + 1, config, states, extra)
                saved = sorted(output.glob("checkpoint-epoch-*.pth"))
                for obsolete in saved[:-config["runtime"]["keep_last_checkpoints"]]:
                    obsolete.unlink()
    dataset.close()
    if args.distributed:
        dist.destroy_process_group()


def build_finetune(config):
    checkpoint = torch.load(ROOT / config["model"]["checkpoint"], map_location="cpu", weights_only=False)
    pretrain = checkpoint["config"]
    backbone = EEGEncoder(pretrain)
    weights = {key[len("backbone."):]: value for key, value in checkpoint["model"].items()
               if key.startswith("backbone.")}
    backbone.load_state_dict(weights, strict=True)
    spec = get_dataset_spec(config["data"]["dataset"])
    patches = spec.signal_length // pretrain["patch_encoder"]["patch_samples"]
    head = config["model"]
    if config["data"]["dataset"] == "isruc":
        return SleepModel(backbone, spec.num_channels, patches, head["head_dropout"])
    return FinetuneModel(backbone, spec.num_channels, patches, spec.num_outputs, head["head_dropout"])


def optimizer_groups(model, config):
    return [
        {"name": "tokenizer", "params": model.backbone.tokenizer.parameters(),
         "lr": config["tokenizer_learning_rate"]},
        {"name": "encoder", "params": list(model.backbone.position.parameters())
         + list(model.backbone.encoder.parameters()), "lr": config["encoder_learning_rate"]},
        {"name": "head", "params": model.head.parameters(), "lr": config["head_learning_rate"]},
    ]


def predict(model, batch, device):
    return model(batch["x"].to(device, non_blocking=True),
                 batch["channel_coordinates"].to(device, non_blocking=True),
                 batch["channel_validity"].to(device, non_blocking=True))


@torch.no_grad()
def evaluate(model, loader, task, device, world):
    model.eval()
    predictions = []
    labels = []
    for batch in loader:
        with autocast(device):
            logits = predict(model, batch, device)
        truth = batch["label"]
        if truth.ndim > 1:
            logits = logits.reshape(-1, logits.shape[-1])
        predictions.append(logits.detach().cpu())
        labels.append(truth.reshape(-1))
    local = (torch.cat(predictions), torch.cat(labels))
    shards = [local]
    if world > 1:
        shards = [None] * world
        dist.all_gather_object(shards, local)
    predictions, labels = [], []
    for logits, truth in shards:
        predictions.append(logits)
        labels.append(truth)
    logits = torch.cat(predictions)
    truth = torch.cat(labels)
    return metrics(task, logits, truth)


def run_finetune(config, args):
    config["seed"] = SEED
    device, rank, world = setup(args.device, args.distributed)
    data = config["data"]
    optimization = config["optimization"]
    spec = get_dataset_spec(data["dataset"])
    output = ROOT / config["runtime"]["output"]
    output.mkdir(parents=True, exist_ok=True)
    batch_size = optimization["batch_size_per_gpu"]
    workers = data["num_workers"]
    accumulation = optimization["gradient_accumulation_steps"]
    datasets = {}
    loaders = {}
    for split in ("train", "val", "test"):
        datasets[split] = spec.dataset_class(data["dataset_dir"], split)
        if split == "train":
            sampler = DistributedSampler(datasets[split], num_replicas=world, rank=rank,
                                          shuffle=True, seed=config["seed"])
        else:
            sampler = range(rank, len(datasets[split]), world)
        loaders[split] = DataLoader(datasets[split], batch_size=batch_size, sampler=sampler,
                                    num_workers=workers, pin_memory=True)
    model = build_finetune(config).to(device)
    optimizer = torch.optim.AdamW(optimizer_groups(model, optimization),
                                  betas=tuple(optimization["adam_betas"]), eps=optimization["adam_epsilon"],
                                  weight_decay=optimization["weight_decay"])
    updates = math.ceil(len(loaders["train"]) / accumulation)
    scheduler = GroupCosineScheduler(optimizer, optimization["epochs"] * updates,
                                     optimization["min_learning_rate"])
    selectors = ["balanced_accuracy", "kappa"]
    if spec.task == "binary":
        selectors = ["balanced_accuracy", "auroc"]
    best = {}
    for name in selectors:
        best[name] = {"score": -float("inf"), "epoch": 0}
    start, step = 0, 0
    if args.resume:
        start, extra = load_checkpoint(ROOT / args.resume, model, optimizer, scheduler, device, rank)
        step, best = extra["step"], extra["best"]
    trainer = model
    if args.distributed:
        trainer = DistributedDataParallel(model, device_ids=[device.index])
    for epoch in range(start, optimization["epochs"]):
        loaders["train"].sampler.set_epoch(epoch)
        trainer.train()
        optimizer.zero_grad(set_to_none=True)
        for index, batch in enumerate(loaders["train"]):
            group_start = index // accumulation * accumulation
            group_size = min(accumulation, len(loaders["train"]) - group_start)
            update = (index + 1) % accumulation == 0 or index + 1 == len(loaders["train"])
            labels = batch["label"].to(device, non_blocking=True)
            with autocast(device):
                logits = predict(trainer, batch, device)
                loss = downstream_loss(spec.task, logits, labels, optimization)
            (loss / group_size).backward()
            if update:
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), optimization["gradient_clip_norm"],
                                                      error_if_nonfinite=True)
                learning_rates = scheduler.step()
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if rank == 0 and (step == 1 or step % config["runtime"]["log_every_steps"] == 0):
                    append_record(output / "metrics.jsonl", {"epoch": epoch + 1, "step": step,
                                  "loss": float(loss), "lr_used": learning_rates,
                                  "pre_clip_norm": float(norm),
                                  "clipped": float(norm) > optimization["gradient_clip_norm"]})
        validation = evaluate(model, loaders["val"], spec.task, device, world)
        if rank == 0:
            append_record(output / "validation.jsonl", {"epoch": epoch + 1, **validation})
        for selector in selectors:
            score = validation[selector]
            if best[selector]["epoch"] == 0 or score > best[selector]["score"]:
                best[selector] = {"score": score, "epoch": epoch + 1}
                if rank == 0:
                    torch.save(model.state_dict(), output / ("best-" + selector + ".pth"))
        states = collect_rng(device, world)
        if rank == 0:
            save_checkpoint(output / "last.pth", model, optimizer, scheduler, epoch + 1, config, states,
                            {"step": step, "best": best})
    if args.distributed:
        dist.barrier()
    result = {"_training": {"epochs_completed": epoch + 1}}
    for selector in selectors:
        model.load_state_dict(torch.load(output / ("best-" + selector + ".pth"), map_location=device,
                                         weights_only=True), strict=True)
        test = evaluate(model, loaders["test"], spec.task, device, world)
        result[selector] = {"selection": best[selector], "test": test}
    if rank == 0:
        (output / "result.json").write_text(json.dumps(result, indent=2))
    if args.distributed:
        dist.destroy_process_group()
