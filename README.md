# DualBrain

DualBrain is an EEG foundation model that combines spatial-first and temporal-first attention with spherical harmonic electrode encoding.

![DualBrain model architecture](overview.png)

## Pretraining and fine-tuning

[Download the training code](https://github.com/leeminjae007/DualBrain/raw/refs/heads/main/DualBrain.zip). Extract the archive and run the following commands from the directory containing `pretrain.py`. Supply a processed pretraining LMDB and a processed CHB-MIT dataset.

```bash
conda env create -f environment.yml
conda activate dualbrain
python pretrain.py --data-dir /path/to/pretrain-lmdb --output runs/pretrain
python finetune.py --dataset chb --data-dir /path/to/chb --checkpoint runs/pretrain/checkpoint-epoch-0040.pth --output runs/chb
```

The archive includes the model, dataset readers, training configurations, and a README with additional dataset options.

[Earlier experiment documentation](https://github.com/leeminjae007/DualBrain/blob/a39fbdadbaf930d1d22e3b48fbc1dde64b659b36/README.md)
