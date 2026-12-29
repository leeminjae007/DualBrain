import argparse
from src.training.runtime import ROOT, SEED
import torch
import yaml
from src.training.engine import run_finetune


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/downstream.yaml")
    parser.add_argument("--data-dir", required=True, help="Processed downstream dataset directory")
    parser.add_argument("--checkpoint", required=True, help="Final pretraining checkpoint")
    parser.add_argument("--dataset", default="chb")
    parser.add_argument("--output", required=True)
    parser.add_argument("--class-counts", nargs=2, type=int, metavar=("NEGATIVE", "POSITIVE"),
                        help="Required when switching to a different binary dataset")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--distributed", action="store_true")
    parser.add_argument("--resume")
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(2)
    config = yaml.safe_load((ROOT / args.config).read_text())
    config["seed"] = SEED
    config["data"]["dataset"] = args.dataset
    config["data"]["dataset_dir"] = args.data_dir
    config["model"]["checkpoint"] = args.checkpoint
    config["runtime"]["output"] = args.output
    if args.class_counts:
        config["optimization"]["class_counts"] = args.class_counts
    elif args.dataset != "chb" and args.dataset in ("siena", "stress", "tuab", "tusz"):
        parser.error("Pass --class-counts NEGATIVE POSITIVE for this binary dataset")
    run_finetune(config, args)
