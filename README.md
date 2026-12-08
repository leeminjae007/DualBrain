# DualBrain

DualBrain is an EEG foundation model that learns how activity at different electrodes changes over time. Each of its three encoder stages combines a spatial-first and a temporal-first attention pathway using an input-dependent gate. Spherical harmonic positional encoding (SHPE) represents electrode locations on the scalp.

![DualBrain architecture with a time-frequency tokenizer, spherical harmonic electrode encoding, and two gated attention pathways.](assets/overview.png)

## Quick start

From the directory containing `pretrain.py`, create the Python 3.9 environment:

```bash
conda env create -f environment.yml
conda activate dualbrain
```

Pretrain on a processed EEG LMDB, then fine-tune on processed CHB-MIT data. Replace the two data paths with your own.

```bash
python pretrain.py --data-dir /path/to/pretrain-lmdb --output runs/pretrain
python finetune.py --dataset chb --data-dir /path/to/chb --checkpoint runs/pretrain/checkpoint-epoch-0040.pth --output runs/chb
```

## Code and data

- [Model](src/model.py) and [encoder](src/encoder.py) implement the tokenizer-to-decoder pipeline and the two attention paths.
- [Pretraining settings](configs/pretrain.yaml) specify 55% geometry masking, a two-layer decoder, and 40 epochs.
- [Fine-tuning settings](configs/downstream.yaml) provide the CHB-MIT defaults. For another binary task, pass the training split counts with `--class-counts NEGATIVE POSITIVE`.
- [Dataset readers](src/data/datasets/) define the processed input formats for `chb`, `tuev`, `tuab`, `tusz`, `siena`, `faced`, `seed-v`, `stress`, `physio`, `isruc`, and `hmc`.

Both entry points use seed 42. Use `--device cpu` for CPU execution or launch with `torchrun` and `--distributed` for multi-GPU training. Use `--resume` with a trusted training checkpoint to restore training and RNG state.

