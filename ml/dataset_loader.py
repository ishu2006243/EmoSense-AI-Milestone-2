"""
EmoSense AI - Milestone 2: Dataset Loader
Loads the GoEmotions dataset (simplified configuration) via Hugging Face datasets,
caches the train, validation, and test splits into local storage (data/go_emotions/),
and provides multi-hot encoding and PyTorch Dataset abstractions.
"""

import os
import sys
import json
import logging
from typing import Dict, List, Tuple, Any, Optional
import numpy as np

# Ensure project root is in path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import torch
from torch.utils.data import Dataset
from datasets import load_dataset, DatasetDict

from ml.config import (
    DATA_DIR,
    EMOTIONS_28,
    NUM_LABELS,
    ID2LABEL,
    LABEL2ID,
    MAX_SEQ_LENGTH
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("emosense.ml.dataset")

GO_EMOTIONS_DIR = os.path.join(DATA_DIR, "go_emotions")


def download_and_cache_goemotions() -> DatasetDict:
    """
    Downloads GoEmotions dataset (simplified) and saves local copies in data/go_emotions/.
    Preserves train, validation, and test splits strictly without data leakage.
    """
    os.makedirs(GO_EMOTIONS_DIR, exist_ok=True)
    meta_path = os.path.join(GO_EMOTIONS_DIR, "dataset_meta.json")

    logger.info("Loading GoEmotions dataset ('simplified' config)...")
    dataset = None
    # Primary dataset path
    try:
        dataset = load_dataset("google-research-datasets/go_emotions", "simplified")
    except Exception as e1:
        logger.warning(f"Could not load via 'google-research-datasets/go_emotions' ({e1}). Trying 'go_emotions'...")
        try:
            dataset = load_dataset("go_emotions", "simplified")
        except Exception as e2:
            logger.error(f"Failed to load go_emotions: {e2}")
            raise e2

    # Save splits locally
    for split_name in ["train", "validation", "test"]:
        if split_name in dataset:
            split_data = dataset[split_name]
            split_path = os.path.join(GO_EMOTIONS_DIR, f"{split_name}.parquet")
            split_data.to_parquet(split_path)
            logger.info(f"Saved {split_name} split ({len(split_data)} samples) -> {split_path}")

    # Save metadata & label mapping
    meta = {
        "dataset_name": "google-research-datasets/go_emotions",
        "configuration": "simplified",
        "num_emotions": NUM_LABELS,
        "emotions": EMOTIONS_28,
        "train_samples": len(dataset["train"]),
        "validation_samples": len(dataset["validation"]),
        "test_samples": len(dataset["test"]),
        "features": list(dataset["train"].features.keys())
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    logger.info(f"GoEmotions successfully cached at {GO_EMOTIONS_DIR}.")
    return dataset


def load_cached_goemotions() -> DatasetDict:
    """
    Loads GoEmotions from local parquet files if present, else downloads and caches.
    """
    train_path = os.path.join(GO_EMOTIONS_DIR, "train.parquet")
    val_path = os.path.join(GO_EMOTIONS_DIR, "validation.parquet")
    test_path = os.path.join(GO_EMOTIONS_DIR, "test.parquet")

    if os.path.exists(train_path) and os.path.exists(val_path) and os.path.exists(test_path):
        from datasets import Dataset as HFDataset
        import pandas as pd
        logger.info(f"Loading GoEmotions from local parquet cache: {GO_EMOTIONS_DIR}")
        train_df = pd.read_parquet(train_path)
        val_df = pd.read_parquet(val_path)
        test_df = pd.read_parquet(test_path)
        return DatasetDict({
            "train": HFDataset.from_pandas(train_df),
            "validation": HFDataset.from_pandas(val_df),
            "test": HFDataset.from_pandas(test_df)
        })
    else:
        return download_and_cache_goemotions()


def labels_to_multihot(label_ids: List[int], num_labels: int = NUM_LABELS) -> np.ndarray:
    """
    Converts list of label indices (e.g., [1, 15]) to a multi-hot binary vector of length 28.
    """
    vec = np.zeros(num_labels, dtype=np.float32)
    for idx in label_ids:
        if 0 <= idx < num_labels:
            vec[idx] = 1.0
    return vec


def select_balanced_indices(
    label_ids: List[List[int]],
    sample_limit: int,
    num_labels: int = NUM_LABELS,
    seed: int = 42,
) -> List[int]:
    """Select at most sample_limit rows by cycling through shuffled label buckets."""
    if sample_limit <= 0:
        return []
    if sample_limit >= len(label_ids):
        return list(range(len(label_ids)))

    rng = np.random.default_rng(seed)
    indices_by_label = {label_id: [] for label_id in range(num_labels)}
    for row_index, labels in enumerate(label_ids):
        for label_id in set(labels):
            if 0 <= label_id < num_labels:
                indices_by_label[label_id].append(row_index)

    label_order = rng.permutation(num_labels).tolist()
    for indices in indices_by_label.values():
        rng.shuffle(indices)

    selected = []
    selected_set = set()
    positions = {label_id: 0 for label_id in range(num_labels)}
    while len(selected) < sample_limit:
        made_progress = False
        for label_id in label_order:
            candidates = indices_by_label[label_id]
            while positions[label_id] < len(candidates) and candidates[positions[label_id]] in selected_set:
                positions[label_id] += 1
            if positions[label_id] < len(candidates):
                row_index = candidates[positions[label_id]]
                positions[label_id] += 1
                selected.append(row_index)
                selected_set.add(row_index)
                made_progress = True
                if len(selected) == sample_limit:
                    break
        if not made_progress:
            break

    return sorted(selected)


class GoEmotionsTorchDataset(Dataset):
    """
    PyTorch Dataset for multi-label emotion classification with BERT / DistilBERT tokenizers.
    """
    def __init__(self, hf_split, tokenizer, max_length: int = MAX_SEQ_LENGTH):
        self.texts = list(hf_split["text"])
        self.labels = [labels_to_multihot(lbls) for lbls in hf_split["labels"]]
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        text = str(self.texts[idx])
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt"
        )
        item = {key: val.squeeze(0) for key, val in encoding.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.float32)
        return item


if __name__ == "__main__":
    ds = download_and_cache_goemotions()
    print("Train count:", len(ds["train"]))
    print("Val count:", len(ds["validation"]))
    print("Test count:", len(ds["test"]))
