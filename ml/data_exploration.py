"""
EmoSense AI - Milestone 2: Phase 3 Dataset Exploration & EDA
Explores the GoEmotions dataset:
- Train, validation, test sample counts
- Columns & sample records
- 28 emotion categories & label ID conversion
- Frequency of each emotion
- Class imbalance analysis
- Multi-label distribution (0, 1, 2, 3+ labels)
- Missing or invalid records check
- Generates high-resolution visualization charts in reports/eda/
- Exports statistical summaries to CSV and markdown
"""

import os
import sys
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from ml.config import (
    REPORTS_DIR,
    EMOTIONS_28,
    NUM_LABELS,
    ID2LABEL
)
from ml.dataset_loader import load_cached_goemotions

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("emosense.ml.eda")

EDA_DIR = os.path.join(REPORTS_DIR, "eda")
os.makedirs(EDA_DIR, exist_ok=True)


def explore_dataset():
    logger.info("Loading cached GoEmotions dataset...")
    ds = load_cached_goemotions()

    train_ds = ds["train"]
    val_ds = ds["validation"]
    test_ds = ds["test"]

    # 1. Sample Counts
    total_samples = len(train_ds) + len(val_ds) + len(test_ds)
    counts = {
        "Split": ["Train", "Validation", "Test", "Total"],
        "Sample Count": [len(train_ds), len(val_ds), len(test_ds), total_samples],
        "Percentage": [
            f"{len(train_ds)/total_samples*100:.2f}%",
            f"{len(val_ds)/total_samples*100:.2f}%",
            f"{len(test_ds)/total_samples*100:.2f}%",
            "100.0%"
        ]
    }
    counts_df = pd.DataFrame(counts)
    counts_df.to_csv(os.path.join(EDA_DIR, "split_counts.csv"), index=False)
    logger.info("\nDataset Splits:\n%s", counts_df.to_string(index=False))

    # 2. Check Missing / Null records
    train_df = train_ds.to_pandas()
    val_df = val_ds.to_pandas()
    test_df = test_ds.to_pandas()

    def invalid_record_count(df: pd.DataFrame) -> int:
        invalid = 0
        for row in df.itertuples(index=False):
            text = getattr(row, "text", None)
            labels = getattr(row, "labels", None)
            labels = labels.tolist() if isinstance(labels, np.ndarray) else labels
            valid_labels = isinstance(labels, (list, tuple)) and bool(labels)
            if valid_labels:
                valid_labels = all(isinstance(label, (int, np.integer)) and 0 <= label < NUM_LABELS for label in labels)
            if not isinstance(text, str) or not text.strip() or not valid_labels:
                invalid += 1
        return invalid

    quality = {
        "Split": ["Train", "Validation", "Test"],
        "Samples": [len(train_df), len(val_df), len(test_df)],
        "Null cells": [int(train_df.isnull().sum().sum()), int(val_df.isnull().sum().sum()), int(test_df.isnull().sum().sum())],
        "Invalid records": [invalid_record_count(train_df), invalid_record_count(val_df), invalid_record_count(test_df)],
        "Duplicate IDs": [int(train_df["id"].duplicated().sum()), int(val_df["id"].duplicated().sum()), int(test_df["id"].duplicated().sum())],
    }
    quality_df = pd.DataFrame(quality)
    quality_df.to_csv(os.path.join(EDA_DIR, "record_quality.csv"), index=False)
    logger.info("\nRecord quality:\n%s", quality_df.to_string(index=False))

    train_ids, val_ids, test_ids = (set(df["id"].astype(str)) for df in (train_df, val_df, test_df))
    shared_split_ids = len((train_ids & val_ids) | (train_ids & test_ids) | (val_ids & test_ids))

    # 3. Multi-label Analysis
    def get_label_count_dist(df: pd.DataFrame, split_name: str) -> pd.DataFrame:
        lengths = df["labels"].map(len)
        dist = lengths.value_counts().sort_index().reset_index()
        dist.columns = ["Number of Labels", "Sample Count"]
        dist["Percentage"] = (dist["Sample Count"] / len(df) * 100).round(2)
        dist["Split"] = split_name
        return dist

    train_multi_dist = get_label_count_dist(train_df, "Train")
    val_multi_dist = get_label_count_dist(val_df, "Validation")
    test_multi_dist = get_label_count_dist(test_df, "Test")

    combined_multi = pd.concat([train_multi_dist, val_multi_dist, test_multi_dist])
    combined_multi.to_csv(os.path.join(EDA_DIR, "multilabel_distribution.csv"), index=False)
    logger.info("\nMulti-label Distribution (Train):\n%s", train_multi_dist.to_string(index=False))

    # Plot Multi-label distribution
    plt.figure(figsize=(8, 5))
    sns.barplot(data=train_multi_dist, x="Number of Labels", y="Sample Count", palette="viridis")
    plt.title("GoEmotions (Train Split) - Number of Labels per Sample", fontsize=13, fontweight="bold")
    plt.xlabel("Number of Emotion Labels Assigned", fontsize=11)
    plt.ylabel("Number of Samples", fontsize=11)
    for idx, row in train_multi_dist.iterrows():
        plt.text(row["Number of Labels"], row["Sample Count"] + 300, f"{row['Percentage']}%", ha="center", fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(EDA_DIR, "multilabel_counts.png"), dpi=300)
    plt.close()

    # 4. Emotion Category Frequency across splits
    def calculate_emotion_frequencies(df: pd.DataFrame) -> pd.Series:
        freq = {e: 0 for e in EMOTIONS_28}
        for label_list in df["labels"]:
            for lbl in label_list:
                if isinstance(lbl, (int, np.integer)) and 0 <= lbl < NUM_LABELS:
                    freq[ID2LABEL[lbl]] += 1
        return pd.Series(freq)

    train_freq = calculate_emotion_frequencies(train_df)
    val_freq = calculate_emotion_frequencies(val_df)
    test_freq = calculate_emotion_frequencies(test_df)

    freq_df = pd.DataFrame({
        "Emotion": EMOTIONS_28,
        "Train Count": train_freq.values,
        "Train Pct": (train_freq.values / len(train_df) * 100).round(2),
        "Val Count": val_freq.values,
        "Val Pct": (val_freq.values / len(val_df) * 100).round(2),
        "Test Count": test_freq.values,
        "Test Pct": (test_freq.values / len(test_df) * 100).round(2),
    }).sort_values(by="Train Count", ascending=False)

    freq_df.to_csv(os.path.join(EDA_DIR, "emotion_frequencies.csv"), index=False)
    logger.info("\nTop 10 Most Frequent Emotions (Train):\n%s", freq_df.head(10).to_string(index=False))
    logger.info("\nTop 5 Least Frequent Emotions (Train):\n%s", freq_df.tail(5).to_string(index=False))

    # 5. Visualization: Emotion Frequency Bar Chart
    plt.figure(figsize=(14, 8))
    sns.set_theme(style="whitegrid")
    bar_plot = sns.barplot(
        data=freq_df,
        x="Train Count",
        y="Emotion",
        palette="crest"
    )
    plt.title("GoEmotions (Simplified): Distribution of 28 Emotion Categories (Train Split)", fontsize=15, fontweight="bold", pad=15)
    plt.xlabel("Sample Count", fontsize=12)
    plt.ylabel("Emotion Category", fontsize=12)
    for p in bar_plot.patches:
        width = p.get_width()
        bar_plot.annotate(f"{int(width):,}", (width + 120, p.get_y() + p.get_height() / 2.),
                          ha="left", va="center", fontsize=9, color="#333333")
    plt.xlim(0, max(freq_df["Train Count"]) * 1.15)
    plt.tight_layout()
    plt.savefig(os.path.join(EDA_DIR, "emotion_frequency_distribution.png"), dpi=300)
    plt.close()

    # 6. Sample Records Inspection
    sample_records = []
    for idx in range(15):
        row = train_df.iloc[idx]
        emotions_readable = [ID2LABEL[l] for l in row["labels"]]
        sample_records.append({
            "id": row.get("id", str(idx)),
            "text": row["text"],
            "label_ids": row["labels"].tolist() if hasattr(row["labels"], "tolist") else list(row["labels"]),
            "emotion_names": ", ".join(emotions_readable),
            "is_multilabel": len(row["labels"]) > 1
        })
    samples_df = pd.DataFrame(sample_records)
    samples_df.to_csv(os.path.join(EDA_DIR, "sample_records.csv"), index=False)

    # 7. Generate Comprehensive Markdown EDA Report
    train_multi_label_pct = (int(train_df["labels"].apply(len).gt(1).sum()) / len(train_df) * 100) if len(train_df) else 0.0
    quality_summary = "; ".join(
        f"{split}: {int(quality_df.loc[index, 'Null cells'])} null cells, "
        f"{int(quality_df.loc[index, 'Invalid records'])} invalid records"
        for index, split in enumerate(quality["Split"])
    )
    report_content = f"""# EmoSense AI — Milestone 2: Dataset Exploration Report

## 1. GoEmotions Dataset Overview
- **Repository:** `google-research-datasets/go_emotions`
- **Configuration:** `simplified` (Single consolidated dataset curated by Google Research)
- **Task Type:** Multi-Label Text Emotion Classification
- **Domain:** English Reddit comments; the official train/validation/test partitions are preserved.

### Split Summary
| Split | Samples | Percentage |
| :--- | :---: | :---: |
| **Train** | {len(train_ds):,} | {len(train_ds)/total_samples*100:.2f}% |
| **Validation** | {len(val_ds):,} | {len(val_ds)/total_samples*100:.2f}% |
| **Test** | {len(test_ds):,} | {len(test_ds)/total_samples*100:.2f}% |
| **Total** | {total_samples:,} | 100.0% |

- **Null cells and invalid records by split:** {quality_summary}.
- **Duplicate IDs within splits:** {sum(quality['Duplicate IDs'])}; IDs shared across split boundaries: {shared_split_ids}.
- **Leakage prevention:** Original split boundaries are retained; cached locally at `data/go_emotions/`.

---

## 2. Emotion Categories (28 Classes)
The dataset defines 27 nuanced emotions plus 1 neutral class:
`{", ".join(EMOTIONS_28)}`

### Top 5 Most Frequent Classes:
1. **{freq_df.iloc[0]['Emotion']}**: {freq_df.iloc[0]['Train Count']:,} samples ({freq_df.iloc[0]['Train Pct']}%)
2. **{freq_df.iloc[1]['Emotion']}**: {freq_df.iloc[1]['Train Count']:,} samples ({freq_df.iloc[1]['Train Pct']}%)
3. **{freq_df.iloc[2]['Emotion']}**: {freq_df.iloc[2]['Train Count']:,} samples ({freq_df.iloc[2]['Train Pct']}%)
4. **{freq_df.iloc[3]['Emotion']}**: {freq_df.iloc[3]['Train Count']:,} samples ({freq_df.iloc[3]['Train Pct']}%)
5. **{freq_df.iloc[4]['Emotion']}**: {freq_df.iloc[4]['Train Count']:,} samples ({freq_df.iloc[4]['Train Pct']}%)

### Top 5 Rare Classes (High Imbalance Challenge):
1. **{freq_df.iloc[-1]['Emotion']}**: {freq_df.iloc[-1]['Train Count']:,} samples ({freq_df.iloc[-1]['Train Pct']}%)
2. **{freq_df.iloc[-2]['Emotion']}**: {freq_df.iloc[-2]['Train Count']:,} samples ({freq_df.iloc[-2]['Train Pct']}%)
3. **{freq_df.iloc[-3]['Emotion']}**: {freq_df.iloc[-3]['Train Count']:,} samples ({freq_df.iloc[-3]['Train Pct']}%)
4. **{freq_df.iloc[-4]['Emotion']}**: {freq_df.iloc[-4]['Train Count']:,} samples ({freq_df.iloc[-4]['Train Pct']}%)
5. **{freq_df.iloc[-5]['Emotion']}**: {freq_df.iloc[-5]['Train Count']:,} samples ({freq_df.iloc[-5]['Train Pct']}%)

---

## 3. Multi-Label Characteristics
| Number of Labels | Train Samples | Percentage |
| :---: | :---: | :---: |
"""
    for _, row in train_multi_dist.iterrows():
        report_content += f"| {int(row['Number of Labels'])} | {int(row['Sample Count']):,} | {row['Percentage']}% |\n"

    report_content += f"""
**{train_multi_label_pct:.2f}%** of training samples carry multiple emotional labels. The task is trained as multi-label classification with sigmoid probabilities and binary cross-entropy, not single-label softmax.

---

## 4. Visualizations Produced
- `reports/eda/emotion_frequency_distribution.png`: Complete bar chart of all 28 emotions.
- `reports/eda/multilabel_counts.png`: Distribution of label counts per sentence.
- `reports/eda/emotion_frequencies.csv`: Tabular frequency breakdown across all splits.
- `reports/eda/record_quality.csv`: Null, invalid-record, and duplicate-ID checks by split.
"""
    with open(os.path.join(EDA_DIR, "eda_report.md"), "w", encoding="utf-8") as f:
        f.write(report_content)

    logger.info("EDA successfully completed! Report written to %s.", os.path.join(EDA_DIR, "eda_report.md"))
    return True


if __name__ == "__main__":
    explore_dataset()

