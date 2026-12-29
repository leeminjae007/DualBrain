import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SEED = 42


def setup(device_name, distributed, benchmark=False):
    import random
    import numpy as np
    import torch
    import torch.distributed as dist

    rank = 0
    world = 1
    device = torch.device(device_name)
    if distributed:
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
        dist.init_process_group("nccl")
        rank = dist.get_rank()
        world = dist.get_world_size()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(SEED)
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = benchmark
    return device, rank, world
