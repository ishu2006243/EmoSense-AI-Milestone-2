"""
EmoSense AI - Milestone 2: Preprocessing & Tokenization Pipeline
Implements fast vectorized multi-label tokenization, multi-hot vector conversion,
attention masking, and PyTorch-compatible dataset preparation
for BERT and DistilBERT.
"""

import os
import sys
import logging
from typing import Dict, List, Any, Optional, Tuple
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from ml.config import (
    NUM_LABELS,
    MAX_SEQ_LENGTH,
    ID2LABEL,
    LABEL2ID,
    EMOTIONS_28
)
from ml.dataset_loader import labels_to_multihot, load_cached_goemotions

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("emosense.ml.preprocess")


class FastMultiLabelEmotionDataset(Dataset):
    """
    High-performance PyTorch Dataset:
    - Pre-tokenizes all texts in a single fast vectorized C++ call up-front
    - Constant-time O(1) tensor slicing during DataLoader iteration
    - Attention masks and 28-dimensional multi-hot binary float labels
    """
    def __init__(
        self,
        texts: List[str],
        labels: List[List[int]],
        tokenizer,
        max_length: int = MAX_SEQ_LENGTH
    ):
        text_list = [str(t) for t in texts]
        self.encodings = tokenizer(
            text_list,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt"
        )
        multihot_arr = np.array([labels_to_multihot(lbl_list, num_labels=NUM_LABELS) for lbl_list in labels], dtype=np.float32)
        self.labels = torch.tensor(multihot_arr, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        item = {
            "input_ids": self.encodings["input_ids"][index],
            "attention_mask": self.encodings["attention_mask"][index]
        }
        if "token_type_ids" in self.encodings:
            item["token_type_ids"] = self.encodings["token_type_ids"][index]
        item["labels"] = self.labels[index]
        return item


# Alias for backward compatibility
MultiLabelEmotionDataset = FastMultiLabelEmotionDataset
