import argparse
from src.training.runtime import ROOT, SEED
import torch
import yaml
from src.training.engine import run_pretrain



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pretrain.yaml")
    parser.add_argument("--data-dir", required=True, help="Processed pretraining LMDB directory")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--distributed", action="store_true")
    parser.add_argument("--resume")
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(2)
    config = yaml.safe_load((ROOT / args.config).read_text())
    config["seed"] = SEED
    config["data"]["dataset_dir"] = args.data_dir
    config["runtime"]["output"] = args.output
    run_pretrain(config, args)
