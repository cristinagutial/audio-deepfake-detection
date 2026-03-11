"""
dataset.py — PyTorch Dataset and DataLoader utilities for Audio Deepfake Detection

Classes:
    DeepfakeDataset  — loads features.pkl (and optionally labels.pkl)
    pad_collate_fn   — pads variable-length sequences within a batch

Usage:
    from scripts.dataset import DeepfakeDataset, pad_collate_fn
    from torch.utils.data import DataLoader

    train_ds = DeepfakeDataset("data/train/features.pkl", "data/train/labels.pkl")
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, collate_fn=pad_collate_fn)
"""

import torch
import pandas as pd
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
from typing import Optional, List, Tuple, Union


class DeepfakeDataset(Dataset):
    """
    PyTorch Dataset for audio deepfake detection.

    Each sample is a 2D feature tensor of shape [321, T] representing
    LFCC + delta + delta-delta coefficients.

    Args:
        features_file (str): Path to features.pkl (DataFrame with 'uttid' and 'features').
        labels_file   (str, optional): Path to labels.pkl (DataFrame with 'uttid' and 'label').
                                       If None, the dataset operates in inference mode.
    """

    def __init__(self, features_file: str, labels_file: Optional[str] = None):
        self.features_df = pd.read_pickle(features_file)
        self.has_labels = labels_file is not None

        if self.has_labels:
            labels_df = pd.read_pickle(labels_file)
            self.data = pd.merge(self.features_df, labels_df, on="uttid")
        else:
            self.data = self.features_df

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Union[torch.Tensor, str]]:
        row = self.data.iloc[idx]
        feature = row["features"]

        if not isinstance(feature, torch.Tensor):
            feature = torch.tensor(feature, dtype=torch.float32)
        else:
            feature = feature.float()

        if self.has_labels:
            label = torch.tensor(row["label"], dtype=torch.float32)
            return feature, label
        else:
            return feature, row["uttid"]


def pad_collate_fn(
    batch: List[Tuple],
) -> Tuple[torch.Tensor, Union[torch.Tensor, List[str]]]:
    """
    Custom collate function that pads variable-length feature tensors
    along the time dimension to the maximum length in the batch.

    Input feature shape  : [Feature_Dim, T]
    Output feature shape : [Batch, 1, Feature_Dim, T_max]

    The extra channel dimension (unsqueeze) makes the tensor compatible
    with 2D convolutional layers.
    """
    features = [item[0] for item in batch]

    # Transpose to [T, F] so pad_sequence pads along dim 0 (time)
    features_T_first = [f.transpose(0, 1) for f in features]
    features_padded = pad_sequence(features_T_first, batch_first=True, padding_value=0.0)

    # Restore to [Batch, F, T], then add channel dim → [Batch, 1, F, T]
    features_final = features_padded.transpose(1, 2).unsqueeze(1)

    second = batch[0][1]
    if isinstance(second, torch.Tensor):
        labels = torch.stack([item[1] for item in batch])
        return features_final, labels.unsqueeze(1)
    else:
        uttids = [item[1] for item in batch]
        return features_final, uttids
