"""Evaluate a selected local model on user-supplied SemEval or ISEAR CSV files."""

import argparse
import json
import os
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from ml.config import DECISION_THRESHOLD, EMOTION_POLARITY, EMOTIONS_28, MAX_SEQ_LENGTH

SEMEVAL_POSITIVE = {"anticipation", "joy", "love", "optimism", "trust"}
SEMEVAL_NEGATIVE = {"anger", "disgust", "fear", "pessimism", "sadness"}
SEMEVAL_DIRECT_MAP = {
    "anger": "anger",
    "disgust": "disgust",
    "fear": "fear",
    "joy": "joy",
    "love": "love",
    "optimism": "optimism",
    "sadness": "sadness",
    "surprise": "surprise",
}
ISEAR_MAP = {
    "anger": "anger",
    "disgust": "disgust",
    "fear": "fear",
    "joy": "joy",
    "sadness": "sadness",
    "guilt": "remorse",
    "shame": "embarrassment",
}


def _column_name(columns: Iterable[str], candidates: Iterable[str]) -> Optional[str]:
    lookup = {str(column).strip().lower(): str(column) for column in columns}
    return next((lookup[name] for name in candidates if name in lookup), None)


def _parse_labels(value: Any) -> List[str]:
    if isinstance(value, (list, tuple, set, np.ndarray)):
        return [str(item).strip().lower() for item in value]
    if pd.isna(value):
        return []
    text = str(value).strip().strip("[]")
    return [part.strip().strip("\"'").lower() for part in text.replace(";", ",").split(",") if part.strip()]


def load_semeval_rows(csv_path: str) -> List[Tuple[str, List[str]]]:
    frame = pd.read_csv(csv_path)
    text_column = _column_name(frame.columns, ("text", "tweet", "sentence", "comment"))
    if not text_column:
        raise ValueError("SemEval CSV needs a text, tweet, sentence, or comment column.")
    known_columns = [str(column) for column in frame.columns if str(column).strip().lower() in (SEMEVAL_POSITIVE | SEMEVAL_NEGATIVE | {"surprise", "disgust"})]
    label_column = _column_name(frame.columns, ("labels", "emotions", "emotion"))
    rows = []
    for _, row in frame.iterrows():
        text = str(row[text_column]).strip()
        if not text or text.lower() == "nan":
            continue
        if known_columns:
            labels = [column.strip().lower() for column in known_columns if str(row[column]).strip().lower() in {"1", "1.0", "true", "yes"}]
        elif label_column:
            labels = _parse_labels(row[label_column])
        else:
            raise ValueError("SemEval CSV needs emotion indicator columns or a labels/emotion column.")
        rows.append((text, labels))
    return rows


def semeval_polarity_gold(labels: List[str]) -> Optional[str]:
    normalized = {label.strip().lower() for label in labels}
    positive = bool(normalized & SEMEVAL_POSITIVE)
    negative = bool(normalized & SEMEVAL_NEGATIVE)
    if positive == negative:
        return None
    return "positive" if positive else "negative"


def load_isear_rows(csv_path: str) -> List[Tuple[str, str]]:
    frame = pd.read_csv(csv_path)
    text_column = _column_name(frame.columns, ("text", "sentence", "response", "content"))
    label_column = _column_name(frame.columns, ("emotion", "label", "category"))
    if not text_column or not label_column:
        raise ValueError("ISEAR CSV must contain text and emotion/label/category columns.")
    rows = []
    for _, row in frame.iterrows():
        text = str(row[text_column]).strip()
        label = str(row[label_column]).strip().lower()
        if text and text.lower() != "nan" and label in ISEAR_MAP:
            rows.append((text, ISEAR_MAP[label]))
    return rows


def _predict(texts: List[str], model_dir: str, batch_size: int) -> Tuple[np.ndarray, float]:
    if not os.path.isfile(os.path.join(model_dir, "config.json")):
        raise FileNotFoundError(f"No fine-tuned local checkpoint found at {model_dir}.")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True)
    if model.config.num_labels != len(EMOTIONS_28):
        raise ValueError("The external evaluator requires a fine-tuned 28-label GoEmotions model.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    threshold = DECISION_THRESHOLD
    history_path = os.path.join(model_dir, "training_history.json")
    if os.path.isfile(history_path):
        with open(history_path, encoding="utf-8") as history_file:
            threshold = float(json.load(history_file).get("best_threshold", threshold))

    outputs = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = tokenizer(
                texts[start:start + batch_size],
                truncation=True,
                padding=True,
                max_length=MAX_SEQ_LENGTH,
                return_tensors="pt",
            )
            batch = {key: value.to(device) for key, value in batch.items()}
            outputs.append(torch.sigmoid(model(**batch).logits).cpu().numpy())
    return np.vstack(outputs), threshold


def _evaluate_semeval(rows: List[Tuple[str, List[str]]], probabilities: np.ndarray, threshold: float) -> Dict[str, Any]:
    mapped_names = list(SEMEVAL_DIRECT_MAP)
    indices = [EMOTIONS_28.index(SEMEVAL_DIRECT_MAP[name]) for name in mapped_names]
    targets = np.zeros((len(rows), len(indices)), dtype=np.int8)
    for row_index, (_, source_labels) in enumerate(rows):
        for label in source_labels:
            if label in SEMEVAL_DIRECT_MAP:
                targets[row_index, mapped_names.index(label)] = 1
    keep = targets.sum(axis=1) > 0
    if not keep.any():
        raise ValueError("No SemEval rows contain a directly mapped GoEmotions label.")
    predictions = (probabilities[:, indices] >= threshold).astype(np.int8)
    polarity_gold = []
    polarity_pred = []
    positive_indices = [index for index, name in enumerate(EMOTIONS_28) if EMOTION_POLARITY[name] == "positive"]
    negative_indices = [index for index, name in enumerate(EMOTIONS_28) if EMOTION_POLARITY[name] == "negative"]
    for row_index, (_, labels) in enumerate(rows):
        gold = semeval_polarity_gold(labels)
        if gold is not None:
            polarity_gold.append(gold)
            polarity_pred.append("positive" if probabilities[row_index, positive_indices].sum() >= probabilities[row_index, negative_indices].sum() else "negative")

    return {
        "source_rows": len(rows),
        "emotion_rows_evaluated": int(keep.sum()),
        "emotion_label_mapping": SEMEVAL_DIRECT_MAP,
        "emotion_macro_f1": float(f1_score(targets[keep], predictions[keep], average="macro", zero_division=0)),
        "emotion_micro_f1": float(f1_score(targets[keep], predictions[keep], average="micro", zero_division=0)),
        "polarity_rows_evaluated": len(polarity_gold),
        "binary_polarity_mapping": {
            "positive": sorted(SEMEVAL_POSITIVE),
            "negative": sorted(SEMEVAL_NEGATIVE),
            "excluded_mixed_or_neutral": True,
            "prediction_rule": "sum mapped positive GoEmotions probabilities versus sum mapped negative probabilities; ties count as positive",
        },
        "binary_polarity_accuracy": float(accuracy_score(polarity_gold, polarity_pred)) if polarity_gold else None,
    }


def _evaluate_isear(rows: List[Tuple[str, str]], probabilities: np.ndarray) -> Dict[str, Any]:
    names = sorted(set(label for _, label in rows))
    indices = [EMOTIONS_28.index(name) for name in names]
    targets = [label for _, label in rows]
    predictions = [names[int(np.argmax(probabilities[index, indices]))] for index in range(len(rows))]
    return {
        "source_rows": len(rows),
        "rows_evaluated": len(rows),
        "label_mapping": ISEAR_MAP,
        "accuracy": float(accuracy_score(targets, predictions)),
        "macro_f1": float(f1_score(targets, predictions, labels=names, average="macro", zero_division=0)),
        "labels_present": names,
    }


def evaluate_external(semeval_csv: Optional[str], isear_csv: Optional[str], model_dir: str, batch_size: int = 16) -> Dict[str, Any]:
    report: Dict[str, Any] = {
        "model_dir": os.path.abspath(model_dir),
        "status": "not_evaluated",
        "semeval": {"status": "not supplied", "source": "SemEval-2018 Task 1 Affect in Tweets"},
        "isear": {"status": "not supplied", "source": "International Survey on Emotion Antecedents and Reactions"},
        "limitations": ["External datasets are not included in this repository; no external metrics are produced without user-supplied source files."],
    }
    if not semeval_csv and not isear_csv:
        return report
    if not os.path.isfile(os.path.join(model_dir, "config.json")):
        report["status"] = "blocked_missing_finetuned_model"
        return report

    if semeval_csv:
        rows = load_semeval_rows(semeval_csv)
        probabilities, threshold = _predict([text for text, _ in rows], model_dir, batch_size)
        report["semeval"] = {"status": "evaluated", "path": os.path.abspath(semeval_csv), "threshold": threshold, **_evaluate_semeval(rows, probabilities, threshold)}
    if isear_csv:
        rows = load_isear_rows(isear_csv)
        probabilities, threshold = _predict([text for text, _ in rows], model_dir, batch_size)
        report["isear"] = {"status": "evaluated", "path": os.path.abspath(isear_csv), "threshold": threshold, **_evaluate_isear(rows, probabilities)}
    report["status"] = "evaluated"
    report["limitations"] = [
        "SemEval binary polarity excludes samples with both positive and negative gold labels and samples without a mapped polarity.",
        "Emotion labels across datasets are not perfectly equivalent; mappings are explicit but remain approximate.",
        "The ISEAR adapter expects a CSV with text and emotion/label/category columns; normalize the licensed source file to that schema if needed.",
    ]
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a selected fine-tuned model on supplied SemEval and/or ISEAR CSV files.")
    parser.add_argument("--model_dir", default=os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "best_model"))
    parser.add_argument("--semeval_csv")
    parser.add_argument("--isear_csv")
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()
    result = evaluate_external(args.semeval_csv, args.isear_csv, args.model_dir, args.batch_size)
    output_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "reports", "external_evaluation.json")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as report_file:
        json.dump(result, report_file, indent=2)
    print(json.dumps(result, indent=2))