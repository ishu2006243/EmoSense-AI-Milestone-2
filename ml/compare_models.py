"""Evaluate trained BERT and DistilBERT checkpoints on the untouched test split."""

import argparse
import json
import os
import shutil
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import multilabel_confusion_matrix
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from ml.config import BERT_MODEL_DIR, DISTILBERT_MODEL_DIR, EMOTIONS_28, REPORTS_DIR
from ml.dataset_loader import load_cached_goemotions
from ml.evaluation import compute_multilabel_metrics
from ml.preprocessing import FastMultiLabelEmotionDataset


MODEL_PATHS = {"BERT": BERT_MODEL_DIR, "DistilBERT": DISTILBERT_MODEL_DIR}


def _read_training_history(model_dir: str) -> Dict[str, Any]:
    history_path = os.path.join(model_dir, "training_history.json")
    if not os.path.isfile(os.path.join(model_dir, "config.json")) or not os.path.isfile(history_path):
        raise FileNotFoundError(f"No trained checkpoint and training history found in {model_dir}.")
    with open(history_path, encoding="utf-8") as history_file:
        history = json.load(history_file)
    if "best_threshold" not in history or "final_metrics" not in history:
        raise ValueError(f"Training history is missing validation threshold/metrics: {history_path}")
    return history


def _predict_checkpoint(model_dir: str, dataset, batch_size: int, device: torch.device):
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True).to(device)
    model.eval()
    torch_dataset = FastMultiLabelEmotionDataset(dataset["text"], dataset["labels"], tokenizer)
    loader = DataLoader(torch_dataset, batch_size=batch_size, shuffle=False)
    all_probabilities: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []
    with torch.inference_mode():
        for batch in loader:
            targets = batch.pop("labels")
            inputs = {key: value.to(device) for key, value in batch.items()}
            logits = model(**inputs).logits
            all_probabilities.append(torch.sigmoid(logits).cpu().numpy())
            all_targets.append(targets.numpy())
    return np.vstack(all_targets), np.vstack(all_probabilities)


def compare_models(batch_size: int = 8, promote: bool = False, test_limit: int | None = None) -> Dict[str, Any]:
    missing = [
        {"model": name, "checkpoint": os.path.abspath(path)}
        for name, path in MODEL_PATHS.items()
        if not os.path.isfile(os.path.join(path, "config.json"))
        or not os.path.isfile(os.path.join(path, "training_history.json"))
    ]
    if missing:
        report = {
            "status": "not_evaluated",
            "reason": "Fine-tuned checkpoints and their validation histories are required; pretrained base weights are not evaluation results.",
            "missing_checkpoints": missing,
        }
        os.makedirs(REPORTS_DIR, exist_ok=True)
        with open(os.path.join(REPORTS_DIR, "test_results.json"), "w", encoding="utf-8") as results_file:
            json.dump(report, results_file, indent=2)
        return report

    torch.set_num_threads(min(torch.get_num_threads(), 8))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_split = load_cached_goemotions()["test"]
    test_split_samples = len(test_split)
    if test_limit is not None and 0 < test_limit < test_split_samples:
        test_split = test_split.shuffle(seed=42).select(range(test_limit))
    os.makedirs(os.path.join(REPORTS_DIR, "figures"), exist_ok=True)
    summary_rows = []
    emotion_rows = []
    error_rows = []
    histories: Dict[str, Dict[str, Any]] = {}
    results: Dict[str, Any] = {}

    for model_name, model_dir in MODEL_PATHS.items():
        history = _read_training_history(model_dir)
        histories[model_name] = history
        targets, probabilities = _predict_checkpoint(model_dir, test_split, batch_size, device)
        threshold = float(history["best_threshold"])
        metrics = compute_multilabel_metrics(targets, probabilities, EMOTIONS_28, threshold)
        results[model_name] = {
            "validation_macro_f1": float(history["final_metrics"]["macro_f1"]),
            "training_samples": int(history["training_samples"]),
            "validation_samples": int(history["validation_samples"]),
            "training_split_samples": int(history["training_split_samples"]),
            "validation_split_samples": int(history["validation_split_samples"]),
            "full_split_training": (
                history["training_samples"] == history["training_split_samples"]
                and history["validation_samples"] == history["validation_split_samples"]
            ),
            "test_samples": len(test_split),
            "test_split_samples": test_split_samples,
            "test": metrics,
        }
        summary_rows.append({
            "model": model_name,
            "training_samples": results[model_name]["training_samples"],
            "validation_samples": results[model_name]["validation_samples"],
            "full_split_training": results[model_name]["full_split_training"],
            "test_samples": results[model_name]["test_samples"],
            "test_split_samples": results[model_name]["test_split_samples"],
            "validation_macro_f1": results[model_name]["validation_macro_f1"],
            "test_macro_f1": metrics["macro_f1"],
            "test_micro_f1": metrics["micro_f1"],
            "test_weighted_f1": metrics["weighted_f1"],
            "test_precision_macro": metrics["precision_macro"],
            "test_recall_macro": metrics["recall_macro"],
            "test_subset_accuracy": metrics["subset_accuracy"],
            "test_hamming_loss": metrics["hamming_loss"],
            "threshold": threshold,
            "accuracy_definition": metrics["accuracy_definition"],
        })

        predictions = (probabilities >= threshold).astype(np.int8)
        confusion = multilabel_confusion_matrix(targets, predictions)
        for index, emotion in enumerate(EMOTIONS_28):
            per_class = metrics["per_class"][emotion]
            tn, fp, fn, tp = confusion[index].ravel()
            emotion_rows.append({
                "model": model_name,
                "emotion": emotion,
                "f1": per_class["f1"],
                "support": per_class["support"],
                "predicted_positive": per_class["predicted_positive"],
            })
            error_rows.append({"model": model_name, "emotion": emotion, "true_positive": int(tp), "false_positive": int(fp), "false_negative": int(fn), "true_negative": int(tn)})

        error_frame = pd.DataFrame([row for row in error_rows if row["model"] == model_name]).sort_values("false_negative", ascending=False)
        figure, axis = plt.subplots(figsize=(12, 6))
        positions = np.arange(len(error_frame))
        axis.bar(positions - 0.2, error_frame["false_positive"], width=0.4, label="False positives")
        axis.bar(positions + 0.2, error_frame["false_negative"], width=0.4, label="False negatives")
        axis.set_xticks(positions, error_frame["emotion"], rotation=60, ha="right")
        axis.set_ylabel("Count")
        axis.set_title(f"{model_name} test-set error counts by emotion")
        axis.legend()
        figure.tight_layout()
        figure.savefig(os.path.join(REPORTS_DIR, "figures", f"{model_name.lower()}_test_errors.png"), dpi=160)
        plt.close(figure)

    comparison = pd.DataFrame(summary_rows)
    comparison.to_csv(os.path.join(REPORTS_DIR, "model_comparison.csv"), index=False)
    pd.DataFrame(emotion_rows).to_csv(os.path.join(REPORTS_DIR, "emotion_wise_performance.csv"), index=False)
    pd.DataFrame(error_rows).to_csv(os.path.join(REPORTS_DIR, "error_analysis.csv"), index=False)

    selected_name = max(histories, key=lambda name: histories[name]["final_metrics"]["macro_f1"])
    full_split_training = all(
        history.get("training_samples") == history.get("training_split_samples")
        and history.get("validation_samples") == history.get("validation_split_samples")
        for history in histories.values()
    )
    selected = {
        "status": "selected" if full_split_training else "smoke_only_not_promotable",
        "model": selected_name if full_split_training else None,
        "smoke_best_model": selected_name if not full_split_training else None,
        "checkpoint": os.path.abspath(MODEL_PATHS[selected_name]),
        "selection_basis": "validation macro F1; test scores were not used for model selection",
        "full_split_training": full_split_training,
    }
    results["status"] = "evaluated"
    test_scope = "full official test split" if len(test_split) == test_split_samples else f"{len(test_split)}-row fixed-seed subset of the official test split"
    training_scope = "full-split-trained models" if full_split_training else "smoke-trained models"
    results["evaluation_scope"] = f"{test_scope}; {training_scope}"
    results["selected_model"] = selected
    with open(os.path.join(REPORTS_DIR, "test_results.json"), "w", encoding="utf-8") as results_file:
        json.dump(results, results_file, indent=2)
    with open(os.path.join(REPORTS_DIR, "selected_model.json"), "w", encoding="utf-8") as selected_file:
        json.dump(selected, selected_file, indent=2)

    if promote:
        if not full_split_training:
            raise ValueError("Smoke-trained checkpoints cannot be promoted. Train on the full official train and validation splits first.")
        target_dir = os.path.join(os.path.dirname(BERT_MODEL_DIR), "best_model")
        if os.path.exists(target_dir):
            raise FileExistsError(f"Refusing to overwrite existing model directory: {target_dir}")
        shutil.copytree(MODEL_PATHS[selected_name], target_dir)

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare trained BERT and DistilBERT on the official held-out test split.")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--test_limit", type=int, default=None, help="Optional fixed-seed test subset for a smoke comparison; default evaluates the full test split.")
    parser.add_argument("--promote", action="store_true", help="Copy the validation-selected model to models/best_model for API inference; refuses to overwrite an existing folder.")
    args = parser.parse_args()
    report = compare_models(batch_size=args.batch_size, promote=args.promote, test_limit=args.test_limit)
    print(json.dumps(report, indent=2))