import json
import math
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from backend import transformer_emotion
from ml.config import EMOTIONS_28


def test_model_dir_uses_configured_absolute_path(monkeypatch, tmp_path):
    monkeypatch.setenv("EMOSENSE_MODEL_DIR", str(tmp_path))

    assert transformer_emotion._model_dir() == tmp_path


def test_model_dir_defaults_to_backend_checkpoint(monkeypatch):
    monkeypatch.delenv("EMOSENSE_MODEL_DIR", raising=False)

    assert transformer_emotion._model_dir() == (
        transformer_emotion.PROJECT_ROOT
        / "backend"
        / "models"
        / "selected_emotion_model"
    )


def test_model_dir_resolves_configured_relative_path_from_project_root(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(transformer_emotion, "PROJECT_ROOT", tmp_path)
    monkeypatch.setenv("EMOSENSE_MODEL_DIR", "drive-checkpoint/models/selected_emotion_model")

    assert transformer_emotion._model_dir() == (
        tmp_path / "drive-checkpoint" / "models" / "selected_emotion_model"
    )


def test_transformer_maps_generic_config_labels_to_project_goemotions_order(
    monkeypatch,
    tmp_path,
):
    logits = [-5.0] * len(EMOTIONS_28)
    logits[EMOTIONS_28.index("joy")] = 2.2
    calls = _install_mock_checkpoint(monkeypatch, tmp_path, logits)
    generic_labels = {
        index: f"LABEL_{index}" for index in range(len(EMOTIONS_28))
    }
    transformers_module = sys.modules["transformers"]
    transformers_module.AutoModelForSequenceClassification.config.id2label = generic_labels
    transformers_module.AutoModelForSequenceClassification.config.label2id = {
        label: index for index, label in generic_labels.items()
    }

    result = transformer_emotion.predict_transformer_emotions(
        "I feel joyful and grateful."
    )

    assert result["available"] is True
    assert result["scores"]["joy"] == pytest.approx(1 / (1 + math.exp(-2.2)))
    assert calls["model_loads"] == 1


def _install_mock_checkpoint(monkeypatch, tmp_path, logits, labels=None):
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    labels = labels or list(EMOTIONS_28)
    model_config = SimpleNamespace(
        num_labels=len(labels),
        id2label={index: label for index, label in enumerate(labels)},
        label2id={label: index for index, label in enumerate(labels)},
        model_type="bert",
    )
    calls = {"model_loads": 0, "tokenizer_loads": 0, "tokenizer_calls": []}

    class MockTokenizer:
        @classmethod
        def from_pretrained(cls, model_dir, local_files_only):
            calls["tokenizer_loads"] += 1
            assert model_dir == tmp_path
            assert local_files_only is True
            return cls()

        def __call__(self, text, **kwargs):
            calls["tokenizer_calls"].append((text, kwargs))
            return {"input_ids": torch.tensor([[1, 2, 3]])}

    class MockModel:
        config = model_config

        @classmethod
        def from_pretrained(cls, model_dir, local_files_only):
            calls["model_loads"] += 1
            assert model_dir == tmp_path
            assert local_files_only is True
            return cls()

        def to(self, device):
            self.device = device
            return self

        def eval(self):
            self.is_eval = True
            return self

        def __call__(self, **_batch):
            assert "input_ids" in _batch
            return SimpleNamespace(logits=torch.tensor([logits], dtype=torch.float32))

    transformers_module = ModuleType("transformers")
    transformers_module.AutoTokenizer = MockTokenizer
    transformers_module.AutoModelForSequenceClassification = MockModel
    monkeypatch.setitem(sys.modules, "transformers", transformers_module)
    monkeypatch.setattr(transformer_emotion, "_model_dir", lambda: tmp_path)
    monkeypatch.setattr(
        transformer_emotion,
        "_classifier_cache",
        transformer_emotion._ClassifierCache(),
    )
    return calls


def test_transformer_reports_missing_checkpoint(monkeypatch, tmp_path):
    monkeypatch.setenv("EMOSENSE_MODEL_DIR", str(tmp_path))
    monkeypatch.setattr(
        transformer_emotion,
        "_classifier_cache",
        transformer_emotion._ClassifierCache(),
    )

    result = transformer_emotion.predict_transformer_emotions("A short test sentence.")

    assert result["available"] is False
    assert result["emotions"] == []
    assert result["scores"] == {}
    assert "EMOSENSE_MODEL_DIR" in result["message"]


def test_empty_input_is_rejected_before_model_loading(monkeypatch):
    monkeypatch.setattr(
        transformer_emotion,
        "_load_classifier",
        lambda: pytest.fail("Empty text must be rejected before loading the model."),
    )

    with pytest.raises(ValueError, match="cannot be empty"):
        transformer_emotion.predict_transformer_emotions("   ")


def test_transformer_loads_once_and_returns_multiple_sigmoid_predictions(
    monkeypatch,
    tmp_path,
):
    labels = list(reversed(EMOTIONS_28))
    logits = [-5.0] * len(labels)
    logits[labels.index("joy")] = 2.2
    logits[labels.index("gratitude")] = 1.4
    calls = _install_mock_checkpoint(monkeypatch, tmp_path, logits, labels)
    monkeypatch.setenv("EMOSENSE_EMOTION_THRESHOLD", "0.75")

    first = transformer_emotion.predict_transformer_emotions("I feel joyful and grateful.")
    second = transformer_emotion.predict_transformer_emotions("Another positive reflection.")

    assert [item["emotion"] for item in first["emotions"]] == ["joy", "gratitude"]
    assert first["emotions"][0]["confidence"] == pytest.approx(1 / (1 + math.exp(-2.2)))
    assert first["scores"]["gratitude"] == pytest.approx(1 / (1 + math.exp(-1.4)))
    assert first["primary_emotion"] == "happiness"
    assert second["available"] is True
    assert calls["model_loads"] == 1
    assert calls["tokenizer_loads"] == 1
    assert calls["tokenizer_calls"][0][1]["max_length"] == transformer_emotion.MAX_SEQ_LENGTH


def test_no_emotion_is_returned_when_none_meets_threshold(monkeypatch, tmp_path):
    logits = [-5.0] * len(EMOTIONS_28)
    logits[EMOTIONS_28.index("joy")] = 2.2
    _install_mock_checkpoint(monkeypatch, tmp_path, logits)
    monkeypatch.setenv("EMOSENSE_EMOTION_THRESHOLD", "0.99")

    result = transformer_emotion.predict_transformer_emotions("A hopeful sentence.")

    assert result["available"] is True
    assert result["emotions"] == []
    assert result["primary_emotion"] is None
    assert result["scores"]["joy"] == pytest.approx(1 / (1 + math.exp(-2.2)))


def test_transformer_uses_label_mapping_file_when_config_mapping_is_unusable(
    monkeypatch,
    tmp_path,
):
    logits = [-5.0] * len(EMOTIONS_28)
    joy_index = EMOTIONS_28.index("joy")
    logits[joy_index] = 2.2
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "label_mapping.json").write_text(
        json.dumps({"id2label": EMOTIONS_28}),
        encoding="utf-8",
    )
    calls = _install_mock_checkpoint(monkeypatch, tmp_path, logits)
    model_config = SimpleNamespace(
        num_labels=len(EMOTIONS_28),
        id2label={index: f"LABEL_{index}" for index in range(len(EMOTIONS_28))},
        label2id={f"LABEL_{index}": index for index in range(len(EMOTIONS_28))},
        model_type="distilbert",
    )

    class MockModel:
        config = model_config

        @classmethod
        def from_pretrained(cls, model_dir, local_files_only):
            calls["model_loads"] += 1
            assert model_dir == tmp_path
            assert local_files_only is True
            return cls()

        def to(self, device):
            self.device = device
            return self

        def eval(self):
            return self

        def __call__(self, **_batch):
            assert "input_ids" in _batch
            return SimpleNamespace(logits=torch.tensor([logits], dtype=torch.float32))

    transformers_module = sys.modules["transformers"]
    transformers_module.AutoModelForSequenceClassification = MockModel
    monkeypatch.setenv("EMOSENSE_EMOTION_THRESHOLD", "0.5")

    result = transformer_emotion.predict_transformer_emotions("A joyful sentence.")

    assert result["available"] is True
    assert result["scores"]["joy"] == pytest.approx(1 / (1 + math.exp(-2.2)))
