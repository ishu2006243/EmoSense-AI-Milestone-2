# EmoSense AI — Milestone 2: Dataset Exploration Report

## 1. GoEmotions Dataset Overview
- **Repository:** `google-research-datasets/go_emotions`
- **Configuration:** `simplified` (Single consolidated dataset curated by Google Research)
- **Task Type:** Multi-Label Text Emotion Classification
- **Domain:** English Reddit comments; the official train/validation/test partitions are preserved.

### Split Summary
| Split | Samples | Percentage |
| :--- | :---: | :---: |
| **Train** | 43,410 | 80.00% |
| **Validation** | 5,426 | 10.00% |
| **Test** | 5,427 | 10.00% |
| **Total** | 54,263 | 100.0% |

- **Null cells and invalid records by split:** Train: 0 null cells, 0 invalid records; Validation: 0 null cells, 0 invalid records; Test: 0 null cells, 0 invalid records.
- **Duplicate IDs within splits:** 0; IDs shared across split boundaries: 0.
- **Leakage prevention:** Original split boundaries are retained; cached locally at `data/go_emotions/`.

---

## 2. Emotion Categories (28 Classes)
The dataset defines 27 nuanced emotions plus 1 neutral class:
`admiration, amusement, anger, annoyance, approval, caring, confusion, curiosity, desire, disappointment, disapproval, disgust, embarrassment, excitement, fear, gratitude, grief, joy, love, nervousness, optimism, pride, realization, relief, remorse, sadness, surprise, neutral`

### Top 5 Most Frequent Classes:
1. **neutral**: 14,219 samples (32.76%)
2. **admiration**: 4,130 samples (9.51%)
3. **approval**: 2,939 samples (6.77%)
4. **gratitude**: 2,662 samples (6.13%)
5. **annoyance**: 2,470 samples (5.69%)

### Top 5 Rare Classes (High Imbalance Challenge):
1. **grief**: 77 samples (0.18%)
2. **pride**: 111 samples (0.26%)
3. **relief**: 153 samples (0.35%)
4. **nervousness**: 164 samples (0.38%)
5. **embarrassment**: 303 samples (0.7%)

---

## 3. Multi-Label Characteristics
| Number of Labels | Train Samples | Percentage |
| :---: | :---: | :---: |
| 1 | 36,308 | 83.64% |
| 2 | 6,541 | 15.07% |
| 3 | 532 | 1.23% |
| 4 | 28 | 0.06% |
| 5 | 1 | 0.0% |

**16.36%** of training samples carry multiple emotional labels. The task is trained as multi-label classification with sigmoid probabilities and binary cross-entropy, not single-label softmax.

---

## 4. Visualizations Produced
- `reports/eda/emotion_frequency_distribution.png`: Complete bar chart of all 28 emotions.
- `reports/eda/multilabel_counts.png`: Distribution of label counts per sentence.
- `reports/eda/emotion_frequencies.csv`: Tabular frequency breakdown across all splits.
- `reports/eda/record_quality.csv`: Null, invalid-record, and duplicate-ID checks by split.
