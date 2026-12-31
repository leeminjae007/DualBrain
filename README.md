<div align="center">

# DualBrain

**DualBrain: Modeling Bidirectional Spatiotemporal Dependencies in EEG Foundation Models**

[Minjae Lee](https://github.com/leeminjae007), Hyeonsu Kim, Xujin Chris Liu, Eric Karl Oermann, Won Hee Lee

*The Fifteenth International Conference on Learning Representations · ICLR 2027*

[![ICLR 2027](https://img.shields.io/badge/ICLR-2027-2457A7?style=flat-square)](https://iclr.cc/Conferences/2027)
[![OpenReview](https://img.shields.io/badge/OpenReview-Paper-8C1B13?style=flat-square)](https://openreview.net/forum?id=1nCeO53bQq)
[![Python 3.9](https://img.shields.io/badge/Python-3.9-3776AB?style=flat-square&logo=python&logoColor=white)](environment.yml)
[![PyTorch 2.0.1](https://img.shields.io/badge/PyTorch-2.0.1-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](requirements.txt)

[Paper](https://openreview.net/forum?id=1nCeO53bQq) · [PDF](https://openreview.net/pdf?id=1nCeO53bQq) · [AIMS Lab](https://sites.google.com/view/khu-aims/publications/conferences) · [Quick start](#quick-start) · [License](#license) · [Citation](#citation)

<img src="assets/overview.png" width="100%" alt="DualBrain encodes EEG patches with temporal and frequency features and electrode positions. Two paths apply spatial and temporal attention in opposite orders. A gate combines their outputs before a decoder reconstructs masked patches.">

</div>

## Overview

An EEG recording can be read in two ways: how a pattern across electrodes evolves over time, or how signals recorded over time relate across electrodes. **DualBrain** learns both views and adapts their relative weight to each input.

We evaluated the **6.33M-parameter backbone** on **11 downstream datasets**, covering tasks from seizure detection and sleep staging to motor imagery and emotion recognition.

| Component | How it works |
| --- | --- |
| [Time–frequency tokenizer](src/modules/tokenizer.py) | Concatenates temporal convolution features and log-magnitude spectrum features into a 200-dimensional token for each one-second patch. |
| [Spherical Harmonic Positional Encoding (SHPE)](src/modules/position_embedding.py) | Represents electrode coordinates with 25 real spherical harmonic basis functions through degree 4 and combines them with sinusoidal time features. |
| [Multi-view Joint Dynamics Encoder (MJDE)](src/encoder.py) | Runs spatial-first and temporal-first attention in parallel. Each of three stages learns a gate for every patch and feature. |
| [Masked reconstruction](src/model.py) | Masks 55% of patches in spatially and temporally related groups. A two-layer decoder reconstructs the missing waveforms using a Smooth L1 loss. |

## Quick start

```bash
git clone https://github.com/leeminjae007/DualBrain.git
cd DualBrain
conda env create -f environment.yml
conda activate dualbrain
```

Run commands from the repository root. Supply your own **processed EEG data**. The examples use CUDA by default; add `--device cpu` for a CPU run. Both training entry points use seed 42.

### Use a pretrained checkpoint

If you already have a **DualBrain pretraining checkpoint**, skip pretraining. The [loader](src/training/engine.py) reads the architecture from `checkpoint["config"]` and strictly loads the `backbone.` entries from `checkpoint["model"]`. A downstream `best-*.pth` file is not a substitute. Only load checkpoints and pickle files you trust.

To check the backbone without a dataset, run this example with a trusted checkpoint at `runs/pretrain/checkpoint-epoch-0040.pth`. The synthetic input uses the checkpoint's channel order.

```python
import torch
from src.model import EEGEncoder

ckpt = torch.load("runs/pretrain/checkpoint-epoch-0040.pth", map_location="cpu", weights_only=False)
encoder = EEGEncoder(ckpt["config"])
weights = {k.removeprefix("backbone."): v for k, v in ckpt["model"].items()
           if k.startswith("backbone.")}
encoder.load_state_dict(weights, strict=True)
encoder.eval()

coords = encoder.default_channel_coordinates.unsqueeze(0)
valid = torch.ones(1, 19, dtype=torch.bool)
visible = torch.ones(1, 19, 30, dtype=torch.bool)
with torch.inference_mode():
    features = encoder(torch.randn(1, 19, 6000), coords, valid, visible)
print(features.shape)  # [1, 19, 30, 200]: batch, electrodes, patches, features
```

For real recordings, match the signal order to the electrode coordinates, use the training amplitude scale, and adjust both masks to the input dimensions. See [electrode geometry](src/data/electrode_geometry.py).

### Pretrain from scratch

The [pretraining reader](src/data/datasets/pretraining_dataset.py) expects an LMDB with a pickled list of string keys under `__keys__`. Each key maps to a pickled NumPy array of shape **[19, 30, 200]** (electrodes × patches × samples). The [default configuration](configs/pretrain.yaml) uses 30-second segments at 200 Hz and divides amplitudes by 100.

```bash
python pretrain.py --data-dir /path/to/pretrain-lmdb --output runs/pretrain
```

The default run saves `runs/pretrain/checkpoint-epoch-0040.pth` after 40 epochs. For multi-GPU training, launch with `torchrun --nproc_per_node=4 pretrain.py --distributed` and the same data and output arguments. To resume an interrupted run, add `--resume runs/pretrain/last.pth`.

### Downstream fine-tuning

All 11 datasets use [finetune.py](finetune.py). Choose a dataset ID below and follow its linked reader for the expected input format. The [registry](src/data/datasets/registry.py) defines the model input dimensions and output classes.

| Task | Dataset | `--dataset` | Classes |
| --- | --- | --- | ---: |
| Seizure detection | [CHB-MIT](src/data/datasets/chb_dataset.py) | `chb` | 2 |
| Seizure detection | [Siena](src/data/datasets/siena_dataset.py) | `siena` | 2 |
| Seizure detection | [TUSZ](src/data/datasets/tuh_clinical_dataset.py) | `tusz` | 2 |
| Abnormal EEG detection | [TUAB](src/data/datasets/tuab_dataset.py) | `tuab` | 2 |
| Event classification | [TUEV](src/data/datasets/tuev_dataset.py) | `tuev` | 6 |
| Sleep staging | [ISRUC](src/data/datasets/isruc_dataset.py) | `isruc` | 5 |
| Sleep staging | [HMC](src/data/datasets/hmc_dataset.py) | `hmc` | 5 |
| Emotion recognition | [FACED](src/data/datasets/faced_dataset.py) | `faced` | 9 |
| Emotion recognition | [SEED-V](src/data/datasets/seedv_dataset.py) | `seed-v` | 5 |
| Mental stress classification | [Mental Arithmetic](src/data/datasets/stress_dataset.py) | `stress` | 2 |
| Motor imagery | [PhysioNet-MI](src/data/datasets/physio_dataset.py) | `physio` | 4 |

Set `DATASET` to a table ID and `DATA_DIR` to the corresponding processed dataset directory. This example uses a multiclass task:

```bash
DATASET=tuev
DATA_DIR=/path/to/processed/data
python finetune.py --dataset "$DATASET" --data-dir "$DATA_DIR" \
  --config configs/downstream.yaml \
  --checkpoint runs/pretrain/checkpoint-epoch-0040.pth \
  --output "runs/$DATASET"
```

- **Training settings:** [downstream.yaml](configs/downstream.yaml) is a shared template with CHB-MIT defaults. Changing `--dataset` selects a reader and task head, not a new set of learning rates. To use different settings, pass your own YAML with `--config`.
- **Binary tasks:** For `siena`, `stress`, `tuab`, and `tusz`, append `--class-counts NEGATIVE POSITIVE` using the training split only. For `chb`, override the counts if your split differs. Multiclass tasks ignore these counts.

The script fine-tunes both the backbone and the head, selects checkpoints on the validation split, and writes test metrics to `result.json` in the output directory.

## Repository layout

```text
DualBrain/
├── pretrain.py       # Masked EEG reconstruction
├── finetune.py       # Supervised downstream training and evaluation
├── configs/          # Pretraining and fine-tuning settings
├── src/
│   ├── model.py      # Backbone, decoder integration and downstream heads
│   ├── encoder.py    # Dual-path attention and gated fusion
│   ├── modules/      # Tokenization, SHPE, masking and losses
│   ├── data/         # Electrode coordinates and dataset readers
│   └── training/     # Training loops, metrics and checkpoints
└── assets/           # Architecture overview
```

## License

- **Code** — The DualBrain source code is licensed under the [Apache License 2.0](LICENSE).
- **Pretrained weights** — The DualBrain pretrained weights are licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), which permits noncommercial use with attribution.

## Citation

```bibtex
@inproceedings{lee2027dualbrain,
  title     = {{DualBrain}: Modeling Bidirectional Spatiotemporal Dependencies in {EEG} Foundation Models},
  author    = {Lee, Minjae and Kim, Hyeonsu and Liu, Xujin Chris and Oermann, Eric Karl and Lee, Won Hee},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=1nCeO53bQq}
}
```
