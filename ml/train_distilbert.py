"""
EmoSense AI - Milestone 2: Fine-Tuning DistilBERT for Multi-Label Emotion Classification
Pretrained Model: distilbert/distilbert-base-uncased
Output Labels: 28 GoEmotions categories
Problem Type: multi_label_classification (BCEWithLogitsLoss)
Saves fine-tuned model and tokenizer to models/distilbert/
"""

import os
import sys
import json
import time
import argparse
import logging
from typing import Dict, List, Any, Optional
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup
)

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from ml.config import (
    NUM_LABELS,
    ID2LABEL,
    LABEL2ID,
    EMOTIONS_28,
    DISTILBERT_MODEL_DIR,
    REPORTS_DIR,
    MAX_SEQ_LENGTH,
    DECISION_THRESHOLD
)
from ml.preprocessing import FastMultiLabelEmotionDataset
from ml.dataset_loader import load_cached_goemotions, select_balanced_indices
from ml.evaluation import compute_multilabel_metrics as evaluate_multilabel, select_threshold

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("emosense.ml.train_distilbert")

# Utilize all CPU cores for multi-threaded tensor math
torch.set_num_threads(8)


def compute_multilabel_metrics(y_true: np.ndarray, y_pred_probs: np.ndarray, threshold: float = DECISION_THRESHOLD) -> Dict[str, Any]:
    return evaluate_multilabel(y_true, y_pred_probs, EMOTIONS_28, threshold)


def select_balanced_subset(dataset, sample_limit: int = 1800) -> List[int]:
    return select_balanced_indices(dataset["labels"], sample_limit, NUM_LABELS)


def train_distilbert(
    model_name: str = "distilbert/distilbert-base-uncased",
    batch_size: int = 8,
    learning_rate: float = 2e-5,
    epochs: int = 3,
    sample_limit: Optional[int] = None,
    validation_limit: Optional[int] = None,
    device: Optional[str] = None
):
    start_time = time.time()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    np.random.seed(42)
    torch.manual_seed(42)
    os.makedirs(DISTILBERT_MODEL_DIR, exist_ok=True)
    os.makedirs(os.path.join(REPORTS_DIR, "figures"), exist_ok=True)

    print(f"[{time.strftime('%X')}] Initializing DistilBERT ({model_name}) fine-tuning on device={device}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=NUM_LABELS,
        problem_type="multi_label_classification",
        id2label=ID2LABEL,
        label2id=LABEL2ID
    )
    model.to(device)

    # Load GoEmotions splits
    raw_splits = load_cached_goemotions()
    train_raw = raw_splits["train"]
    val_raw = raw_splits["validation"]

    if sample_limit and sample_limit < len(train_raw):
        selected_idx = select_balanced_subset(train_raw, sample_limit=sample_limit)
        train_raw = train_raw.select(selected_idx)
        print(f"[{time.strftime('%X')}] Balanced subset selected: {len(train_raw)} samples across all 28 emotions.", flush=True)

    if validation_limit and validation_limit < len(val_raw):
        val_raw = val_raw.select(range(validation_limit))

    print(f"[{time.strftime('%X')}] Vectorizing and pre-tokenizing datasets (max_length={MAX_SEQ_LENGTH})...", flush=True)
    train_ds = FastMultiLabelEmotionDataset(train_raw["text"], train_raw["labels"], tokenizer, max_length=MAX_SEQ_LENGTH)
    val_ds = FastMultiLabelEmotionDataset(val_raw["text"], val_raw["labels"], tokenizer, max_length=MAX_SEQ_LENGTH)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    warmup_steps = int(total_steps * 0.1)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    criterion = nn.BCEWithLogitsLoss()

    training_history = {
        "train_loss": [],
        "val_loss": [],
        "val_macro_f1": [],
        "val_micro_f1": [],
        "val_subset_acc": [],
        "training_samples": len(train_ds),
        "validation_samples": len(val_ds),
        "training_split_samples": len(raw_splits["train"]),
        "validation_split_samples": len(raw_splits["validation"])
    }

    best_val_macro_f1 = -1.0
    best_metrics = None

    print(f"[{time.strftime('%X')}] Beginning training: {epochs} epochs, {len(train_loader)} batches/epoch, batch_size={batch_size}", flush=True)

    for epoch in range(1, epochs + 1):
        model.train()
        total_train_loss = 0.0
        epoch_start = time.time()

        for step, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            loss = criterion(logits, labels)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            total_train_loss += loss.item()
            if (step + 1) % 15 == 0 or (step + 1) == len(train_loader):
                print(f"  Epoch {epoch}/{epochs} | Step {step+1}/{len(train_loader)} | Batch Loss: {loss.item():.4f}", flush=True)

        avg_train_loss = total_train_loss / len(train_loader)

        # Validation
        model.eval()
        total_val_loss = 0.0
        all_preds = []
        all_targets = []

        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)

                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs.logits
                v_loss = criterion(logits, labels)
                total_val_loss += v_loss.item()

                probs = torch.sigmoid(logits).cpu().numpy()
                all_preds.append(probs)
                all_targets.append(labels.cpu().numpy())

        avg_val_loss = total_val_loss / len(val_loader)
        y_true = np.vstack(all_targets)
        y_probs = np.vstack(all_preds)
        metrics = select_threshold(y_true, y_probs, EMOTIONS_28)

        epoch_duration = time.time() - epoch_start
        print(
            f"==> Epoch {epoch} Complete ({epoch_duration:.1f}s) | "
            f"Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | "
            f"Val Macro F1: {metrics['macro_f1']:.4f} | Val Micro F1: {metrics['micro_f1']:.4f} | "
            f"Subset Acc: {metrics['subset_accuracy']:.4f}",
            flush=True
        )

        training_history["train_loss"].append(round(avg_train_loss, 4))
        training_history["val_loss"].append(round(avg_val_loss, 4))
        training_history["val_macro_f1"].append(metrics["macro_f1"])
        training_history["val_micro_f1"].append(metrics["micro_f1"])
        training_history["val_subset_acc"].append(metrics["subset_accuracy"])

        if metrics["macro_f1"] > best_val_macro_f1:
            best_val_macro_f1 = metrics["macro_f1"]
            best_metrics = metrics
            print(f"  [*] Saving best DistilBERT model checkpoint (Macro F1 = {best_val_macro_f1:.4f})...", flush=True)
            model.save_pretrained(DISTILBERT_MODEL_DIR)
            tokenizer.save_pretrained(DISTILBERT_MODEL_DIR)

    total_training_time = time.time() - start_time
    training_history["total_time_seconds"] = round(total_training_time, 2)
    training_history["final_metrics"] = best_metrics
    training_history["best_threshold"] = best_metrics["threshold"]
    training_history["model_name"] = "DistilBERT (distilbert/distilbert-base-uncased)"

    history_path = os.path.join(DISTILBERT_MODEL_DIR, "training_history.json")
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(training_history, f, indent=2)

    import matplotlib.pyplot as plt
    plt.figure(figsize=(7, 4))
    plt.plot(range(1, epochs + 1), training_history["train_loss"], marker="o", label="Train")
    plt.plot(range(1, epochs + 1), training_history["val_loss"], marker="o", label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Binary cross-entropy loss")
    plt.title("DistilBERT training and validation loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_DIR, "figures", "distilbert_loss.png"), dpi=160)
    plt.close()

    print(f"DistilBERT training finished in {total_training_time:.1f}s. Saved to {DISTILBERT_MODEL_DIR}.", flush=True)
    return training_history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune DistilBERT for multi-label emotion classification.")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--sample_limit", type=int, default=None, help="Optional training subset for a smoke run; default uses all training data.")
    parser.add_argument("--validation_limit", type=int, default=None, help="Optional validation subset for a smoke run; default uses all validation data.")
    parser.add_argument("--device", choices=["cpu", "cuda"], default=None)
    args = parser.parse_args()

    train_distilbert(
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        epochs=args.epochs,
        sample_limit=args.sample_limit,
        validation_limit=args.validation_limit,
        device=args.device
    )
