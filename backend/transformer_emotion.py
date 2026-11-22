"""Optional local transformer inference for GoEmotions multi-label output."""

import json
import logging
import os
import sys
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Mapping, Optional, Tuple

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.config import DECISION_THRESHOLD, EKMAN_MAPPING, EMOTIONS_28, MAX_SEQ_LENGTH

logger = logging.getLogger("emosense.transformer")

_UNAVAILABLE_MESSAGE = (
    "Emotion model checkpoint is unavailable. Place the trained model and tokenizer "
    "files in backend/models/selected_emotion_model or set EMOSENSE_MODEL_DIR."
)
_LOAD_ERROR_MESSAGE = (
    "Emotion model checkpoint could not be loaded. Check its weights, tokenizer, "
    "configuration, and GoEmotions label mapping."
)
_INFERENCE_ERROR_MESSAGE = (
    "Emotion inference failed. Check that the input and checkpoint are compatible."
)


def _model_dir() -> Path:
    configured = os.getenv("EMOSENSE_MODEL_DIR")
    if not configured:
        return PROJECT_ROOT / "backend" / "models" / "selected_emotion_model"
    configured_path = Path(configured)
    return configured_path if configured_path.is_absolute() else PROJECT_ROOT / configured_path


def _uses_generic_label_ids(model_config: Any, num_labels: int) -> bool:
    mapping = getattr(model_config, "id2label", None)
    if not isinstance(mapping, Mapping) or len(mapping) != num_labels:
        return False
    return all(
        str(mapping.get(index, mapping.get(str(index), ""))).strip().lower()
        == f"label_{index}"
        for index in range(num_labels)
    )


def _normalize_label_mapping(mapping: Any, num_labels: int) -> List[str]:
    if isinstance(mapping, list):
        labels = mapping
    elif isinstance(mapping, Mapping):
        indexed_labels: Dict[int, str] = {}
        try:
            for key, value in mapping.items():
                indexed_labels[int(key)] = str(value).strip().lower()
        except (TypeError, ValueError):
            try:
                for label, index in mapping.items():
                    indexed_labels[int(index)] = str(label).strip().lower()
            except (TypeError, ValueError):
                raise ValueError("The checkpoint label mapping is not indexed.")
        if sorted(indexed_labels) != list(range(num_labels)):
            raise ValueError("The checkpoint label IDs must be contiguous.")
        labels = [indexed_labels[index] for index in range(num_labels)]
    else:
        raise ValueError("The checkpoint does not contain a supported label mapping.")

    normalized = [str(label).strip().lower() for label in labels]
    if len(normalized) != num_labels or set(normalized) != set(EMOTIONS_28):
        raise ValueError("The checkpoint labels must match the 28 GoEmotions categories.")
    return normalized


def _load_label_mapping(model_config: Any, model_dir: Path) -> List[str]:
    num_labels = int(model_config.num_labels)
    mapping_file = model_dir / "label_mapping.json"
    if mapping_file.is_file():
        with mapping_file.open(encoding="utf-8") as file:
            mapping_data = json.load(file)
        if isinstance(mapping_data, Mapping):
            mapping_data = mapping_data.get(
                "id2label",
                mapping_data.get("label2id", mapping_data),
            )
        try:
            return _normalize_label_mapping(mapping_data, num_labels)
        except ValueError:
            if not isinstance(model_config.id2label, Mapping):
                raise

    for attribute in ("id2label", "label2id"):
        mapping = getattr(model_config, attribute, None)
        try:
            return _normalize_label_mapping(mapping, num_labels)
        except ValueError:
            continue
    if num_labels == len(EMOTIONS_28) and _uses_generic_label_ids(model_config, num_labels):
        # The project trainer assigns output indices in EMOTIONS_28 order.
        return list(EMOTIONS_28)
    raise ValueError("The checkpoint has no valid GoEmotions label mapping.")


def _decision_threshold(model_dir: Path) -> float:
    configured_threshold = os.getenv("EMOSENSE_EMOTION_THRESHOLD")
    if configured_threshold is not None:
        threshold = float(configured_threshold)
    else:
        threshold = DECISION_THRESHOLD
        history_path = model_dir / "training_history.json"
        if history_path.is_file():
            with history_path.open(encoding="utf-8") as history_file:
                history = json.load(history_file)
            threshold = float(history.get("best_threshold", threshold))

    if not 0 <= threshold <= 1:
        raise ValueError("The emotion decision threshold must be between 0 and 1.")
    return threshold


class _ClassifierCache:
    def __init__(self):
        self._lock = Lock()
        self._loaded_path: Optional[str] = None
        self._classifier: Optional[Tuple[Any, Any, torch.device, Dict[str, Any], List[str]]] = None
        self._failed_path: Optional[str] = None

    def load(self) -> Optional[Tuple[Any, Any, torch.device, Dict[str, Any], List[str]]]:
        model_dir = _model_dir()
        path_key = str(model_dir.resolve())
        if not (model_dir / "config.json").is_file():
            return None
        if self._loaded_path == path_key:
            return self._classifier
        if self._failed_path == path_key:
            return None

        with self._lock:
            if self._loaded_path == path_key:
                return self._classifier
            if self._failed_path == path_key:
                return None
            try:
                from transformers import AutoModelForSequenceClassification, AutoTokenizer

                tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
                model = AutoModelForSequenceClassification.from_pretrained(
                    model_dir,
                    local_files_only=True,
                )
                labels = _load_label_mapping(model.config, model_dir)
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                model.to(device)
                model.eval()

                info = {
                    "name": model_dir.name,
                    "architecture": model.config.model_type,
                    "threshold": _decision_threshold(model_dir),
                    "device": str(device),
                }
                self._loaded_path = path_key
                self._classifier = (tokenizer, model, device, info, labels)
                self._failed_path = None
                return self._classifier
            except (OSError, ValueError, RuntimeError, ImportError, TypeError, KeyError) as exc:
                logger.warning(
                    "Could not load local emotion checkpoint (%s). Keeping baseline active.",
                    type(exc).__name__,
                )
                self._failed_path = path_key
                return None


_classifier_cache = _ClassifierCache()


def _load_classifier() -> Optional[Tuple[Any, Any, torch.device, Dict[str, Any], List[str]]]:
    return _classifier_cache.load()


def _unavailable_result(message: str = _UNAVAILABLE_MESSAGE) -> Dict[str, Any]:
    return {
        "available": False,
        "model": None,
        "message": message,
        "threshold": DECISION_THRESHOLD,
        "emotions": [],
        "scores": {},
        "mapped_scores": {},
        "primary_emotion": None,
    }


def predict_transformer_emotions(text: str) -> Dict[str, Any]:
    """Return sigmoid scores and thresholded labels, or an explicit unavailable result."""
    if not isinstance(text, str):
        raise TypeError("Input text must be a string.")
    if not text.strip():
        raise ValueError("Input text cannot be empty.")

    classifier = _load_classifier()
    if classifier is None:
        message = (
            _LOAD_ERROR_MESSAGE
            if (_model_dir() / "config.json").is_file()
            else _UNAVAILABLE_MESSAGE
        )
        return _unavailable_result(message)

    tokenizer, model, device, info, labels = classifier
    try:
        batch = tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=MAX_SEQ_LENGTH,
            return_tensors="pt",
        )
        batch = {key: value.to(device) for key, value in batch.items()}
        with torch.inference_mode():
            probabilities = torch.sigmoid(model(**batch).logits)[0].cpu().tolist()

        if len(probabilities) != len(labels):
            raise ValueError("Model output count does not match the checkpoint label mapping.")

        scores = {label: float(probabilities[index]) for index, label in enumerate(labels)}
        detected = [
            {"emotion": label, "confidence": score}
            for label, score in scores.items()
            if score >= info["threshold"]
        ]
        detected.sort(key=lambda result: result["confidence"], reverse=True)

        mapped_scores = {name: 0.0 for name in set(EKMAN_MAPPING.values())}
        for emotion, score in scores.items():
            mapped_scores[EKMAN_MAPPING[emotion]] = max(
                mapped_scores[EKMAN_MAPPING[emotion]],
                score,
            )

        primary_emotion = (
            max(mapped_scores, key=mapped_scores.get) if detected else None
        )
        return {
            "available": True,
            "model": info,
            "message": None,
            "threshold": info["threshold"],
            "emotions": detected,
            "scores": scores,
            "mapped_scores": mapped_scores,
            "primary_emotion": primary_emotion,
        }
    except (OSError, ValueError, RuntimeError, TypeError, KeyError) as exc:
        logger.warning(
            "Local emotion inference failed (%s). Keeping baseline active.",
            type(exc).__name__,
        )
        return _unavailable_result(_INFERENCE_ERROR_MESSAGE)
