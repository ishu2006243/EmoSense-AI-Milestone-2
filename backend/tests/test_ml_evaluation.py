import numpy as np
import pytest
import torch

from ml.evaluation import compute_multilabel_metrics, select_threshold
from ml.dataset_loader import labels_to_multihot, select_balanced_indices
from ml.preprocessing import FastMultiLabelEmotionDataset
from ml.external_evaluation import ISEAR_MAP, semeval_polarity_gold


class FixedTokenizer:
    def __call__(self, texts, **kwargs):
        max_length = kwargs["max_length"]
        return {
            "input_ids": torch.ones((len(texts), max_length), dtype=torch.long),
            "attention_mask": torch.ones((len(texts), max_length), dtype=torch.long),
        }


def test_multilabel_metrics_use_subset_accuracy_and_keep_empty_predictions():
    targets = np.array([[1, 0], [0, 1]])
    probabilities = np.array([[0.9, 0.2], [0.1, 0.4]])

    metrics = compute_multilabel_metrics(targets, probabilities, ["joy", "sadness"], 0.5)

    assert metrics["subset_accuracy"] == 0.5
    assert metrics["accuracy_definition"].startswith("subset_accuracy")
    assert metrics["per_class"]["joy"]["support"] == 1
    assert metrics["per_class"]["sadness"]["predicted_positive"] == 0


def test_threshold_selection_returns_validation_metrics():
    targets = np.array([[1, 0], [0, 1]])
    probabilities = np.array([[0.8, 0.2], [0.1, 0.6]])

    result = select_threshold(targets, probabilities, ["joy", "sadness"], np.array([0.3, 0.5, 0.7]))

    assert result["macro_f1"] == 1.0
    assert result["threshold"] in (0.3, 0.5)


@pytest.mark.parametrize("bad_threshold", [-0.1, 1.1])
def test_metrics_reject_invalid_threshold(bad_threshold):
    with pytest.raises(ValueError):
        compute_multilabel_metrics(np.array([[1]]), np.array([[0.8]]), ["joy"], bad_threshold)


def test_multihot_dataset_keeps_multiple_labels_and_attention_masks():
    assert labels_to_multihot([1, 4, 99]).tolist()[1:5] == [1.0, 0.0, 0.0, 1.0]

    dataset = FastMultiLabelEmotionDataset(["mixed emotion text"], [[1, 4]], FixedTokenizer(), max_length=6)
    item = dataset[0]

    assert item["labels"].shape == (28,)
    assert item["labels"][1].item() == 1.0
    assert item["labels"][4].item() == 1.0
    assert item["attention_mask"].shape == (6,)


def test_external_label_mappings_exclude_mixed_polarity():
    assert semeval_polarity_gold(["joy"]) == "positive"
    assert semeval_polarity_gold(["anger"]) == "negative"
    assert semeval_polarity_gold(["joy", "anger"]) is None
    assert ISEAR_MAP["guilt"] == "remorse"
    assert ISEAR_MAP["shame"] == "embarrassment"


def test_balanced_smoke_subset_respects_requested_cap():
    labels = [[label % 4] for label in range(100)]

    selected = select_balanced_indices(labels, sample_limit=17, num_labels=4)

    assert len(selected) == 17
    assert selected == select_balanced_indices(labels, sample_limit=17, num_labels=4)