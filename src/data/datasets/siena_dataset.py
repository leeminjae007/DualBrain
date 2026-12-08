import json
import pickle
from pathlib import Path

from scipy.signal import resample
import torch
from torch.utils.data import Dataset

from src.data.electrode_geometry import (
    resolve_channel_coordinates,
)


SIENA_CHANNELS = (
    "Fp1", "F3", "C3", "P3", "O1", "F7", "T3", "T5", "Fc1", "Fc5",
    "Cp1", "Cp5", "F9", "Fz", "Cz", "Pz", "Fp2", "F4", "C4", "P4",
    "O2", "F8", "T4", "T6", "Fc2", "Fc6", "Cp2", "Cp6", "F10",
)


class SienaDataset(Dataset):
    channel_names = SIENA_CHANNELS
    source_sample_rate = 512
    sample_rate = 200
    segment_seconds = 10
    task = "binary"
    num_outputs = 1

    def __init__(self, data_dir, split):
        self.root = Path(data_dir)
        index_path = Path(data_dir) / f"{split}.json"
        payload = json.loads(index_path.read_text(encoding="utf-8"))
        info = payload["dataset_info"]
        if int(info["sampling_rate"]) != self.source_sample_rate:
            raise ValueError(f"{index_path} has unexpected sample rate")
        if tuple(info["ch_names"]) != self.channel_names:
            raise ValueError(f"{index_path} has unexpected channel order")
        self.samples = tuple(payload["subject_data"])
        self.subject_ids = tuple(str(sample["subject_name"]) for sample in self.samples)
        self.recording_ids = tuple(
            Path(sample["file"]).parent.name for sample in self.samples
        )
        self.channel_coordinates, coordinate_validity = resolve_channel_coordinates(
            self.channel_names
        )
        self.channel_validity = coordinate_validity.clone()
        if not bool(self.channel_validity.all()):
            missing = [
                name for name, valid in zip(self.channel_names, self.channel_validity.tolist())
                if not valid
            ]
            raise ValueError(f"Siena channels lack canonical coordinates: {missing}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        path = self.root / sample["file"]
        with path.open("rb") as source:
            record = pickle.load(source)
        signal = record["X"]
        expected = (len(self.channel_names), self.source_sample_rate * self.segment_seconds)
        if tuple(signal.shape) != expected:
            raise ValueError(f"{path} has {signal.shape}, expected {expected}")
        label = int(record["Y"])
        if label not in (0, 1):
            raise ValueError(f"{path} has invalid binary label {label}")
        signal = resample(signal, self.sample_rate * self.segment_seconds, axis=-1)
        signal = torch.as_tensor(signal * 10000.0, dtype=torch.float32)
        return {
            "x": signal,
            "channel_coordinates": self.channel_coordinates,
            "channel_validity": self.channel_validity,
            "label": torch.tensor(label, dtype=torch.long),
            "subject_id": self.subject_ids[index],
            "recording_id": self.recording_ids[index],
            "sample_id": path.name,
        }
