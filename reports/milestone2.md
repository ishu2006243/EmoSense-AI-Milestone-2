# EmoSense AI Milestone 2

## Status

The dataset cache, multi-label preprocessing, full-split training entrypoints, evaluation utilities, external evaluation adapters, and optional API inference path are implemented. The EDA and application checks have been run in the current environment.

**Full-data model training is not complete.** This machine has CPU-only PyTorch and no visible NVIDIA CUDA tooling. The one-epoch 32-row smoke runs took 24.1 seconds for four DistilBERT batches and 90.6 seconds for four BERT batches. A simple linear extrapolation at batch size 8 is roughly 27 hours (DistilBERT) and 102 hours (BERT) for three full training epochs; actual duration can differ. The base DistilBERT checkpoint was cached and BERT base weights have since been downloaded. Both fine-tuned directories currently contain only smoke-trained checkpoints. Any smoke-split test scores are not full-data benchmark results; no target-level GoEmotions, SemEval, or ISEAR claim is made. Milestone targets remain unverified.

## Dataset Exploration

Source: `google-research-datasets/go_emotions`, `simplified` configuration ([Hugging Face dataset card](https://huggingface.co/datasets/google-research-datasets/go_emotions)). The card lists Apache-2.0 and points to the Google Research repository license. Confirm the current source terms before redistributing data or derived artifacts; retain attribution and citation information. The official train, validation, and test split boundaries are retained in `data/go_emotions/`.

| Split | Samples | Share |
| --- | ---: | ---: |
| Train | 43,410 | 80.00% |
| Validation | 5,426 | 10.00% |
| Test | 5,427 | 10.00% |
| Total | 54,263 | 100.00% |

The EDA found zero null cells, invalid records, duplicate IDs within splits, and IDs shared across split boundaries. Training has 36,308 single-label examples, 6,541 with two labels, 532 with three, 28 with four, and one with five labels. The most frequent training class is neutral (14,219; 32.76%); the least frequent is grief (77; 0.18%). The dataset card notes English Reddit comments and annotation limitations; performance may not generalize to other populations or contexts.

Generated outputs are in `reports/eda/`: split counts, label frequencies, multi-label counts, sample records, record quality checks, and charts. Regenerate them with:

```powershell
.\.venv\Scripts\python.exe -m ml.data_exploration
```

## Training and Comparison

Install project dependencies into the existing root `.venv`:

```powershell
.\.venv\Scripts\python.exe -m pip install -r backend/requirements.txt
```

Train each architecture with the full splits:

```powershell
.\.venv\Scripts\python.exe -m ml.train_bert --epochs 3 --batch_size 8
.\.venv\Scripts\python.exe -m ml.train_distilbert --epochs 3 --batch_size 8
```

Full CPU training may take many hours. Do not use reduced `--sample_limit`/`--validation_limit` runs as benchmark evidence. Each training run saves its best validation-macro-F1 checkpoint, per-class validation results, chosen threshold, training history, and train/validation loss plot. The threshold is chosen from validation macro F1 using sigmoid scores; the test split is not used for threshold or model selection.

### CPU Smoke Runs (Not Milestone Results)

Both model families were fine-tuned for one epoch using the same deterministic 32-row training subset and 32-row validation subset. BERT validation macro/micro F1 was 0.0856/0.0922; DistilBERT was 0.0833/0.0896. Exact-match subset accuracy was 0.0 for both. These deliberately tiny smoke runs only verify that training/checkpoint saving works; they do not represent full-data performance and do not meet the project targets. The trained checkpoints are under `models/bert/` and `models/distilbert/`; they are not promoted to application inference.

A fixed-seed 512-row diagnostic subset of the official 5,427-row test split was evaluated with the smoke checkpoints. BERT: macro F1 0.0723, micro F1 0.0790, subset accuracy 0.0000, Hamming loss 0.9292 at threshold 0.35. DistilBERT: macro F1 0.0731, micro F1 0.0779, subset accuracy 0.0000, Hamming loss 0.9595 at threshold 0.10. These are **smoke-only diagnostic metrics**, not final test results: the model weights saw only 32 training examples, thresholds were chosen on 32 validation examples, and both models predicted nearly every class for most test rows. `reports/model_comparison.csv`, `reports/emotion_wise_performance.csv`, `reports/error_analysis.csv`, and `reports/figures/*_test_errors.png` contain the same scoped run. The all-5,427-row CPU test pass was stopped after roughly 15 CPU minutes with no completed model output; use the full-split evaluator on a GPU or a higher-throughput CPU when comparing full-trained models. Do not select or promote either smoke checkpoint.

Compare checkpoints on the held-out test split:

```powershell
.\.venv\Scripts\python.exe -m ml.compare_models
```

The evaluator writes `reports/model_comparison.csv`, `reports/emotion_wise_performance.csv`, `reports/error_analysis.csv`, `reports/test_results.json`, and per-model test false-positive/false-negative plots. Its accuracy field is subset accuracy: every predicted label for a sample must match exactly. It reports macro/micro/weighted F1, macro precision/recall, Hamming loss, and per-class F1/support. Model selection uses validation macro F1 only.

After reviewing actual results, optionally copy the validation-selected model to the API model directory:

```powershell
.\.venv\Scripts\python.exe -m ml.compare_models --promote
```

Promotion refuses to overwrite an existing `models/best_model/`. Set `EMOSENSE_MODEL_DIR` to use another local checkpoint. The API only loads local files; it never downloads model weights during a request.

## External Evaluation

External datasets are not included. The Hugging Face SemEval-2018 Task 1 repository has the expected English multilabel emotion columns, but its card reports the license as unknown and refers users to the official competition terms. Those terms could not be retrieved from this environment, so that mirror was not downloaded or evaluated. The official ISEAR material page was blocked here; public mirrors found during investigation had no clear license/provenance metadata. Do not evaluate or redistribute either source until the applicable access terms are verified. This workspace has no permitted SemEval/ISEAR CSV inputs.

For SemEval-2018 Task 1 Affect in Tweets, the adapter accepts text plus binary columns named for emotions or a `labels`/`emotion` column. Direct GoEmotions comparisons use anger, disgust, fear, joy, love, optimism, sadness, and surprise. For binary polarity, anticipation/joy/love/optimism/trust map to positive; anger/disgust/fear/pessimism/sadness map to negative. Rows with both polarities or neither are excluded. Prediction compares summed positive and negative GoEmotions probabilities; ties are positive. Report the resulting evaluated-row count alongside accuracy.

For ISEAR, the adapter expects text and emotion/label/category columns. anger, disgust, fear, joy, and sadness map directly; guilt maps to remorse and shame maps to embarrassment. This is an approximate label mapping, not a claim that the taxonomies are equivalent.

```powershell
.\.venv\Scripts\python.exe -m ml.external_evaluation --model_dir models/best_model --semeval_csv path\to\semeval.csv --isear_csv path\to\isear.csv
```

The tool writes `reports/external_evaluation.json`. Without supplied data or a fine-tuned checkpoint, it records a blocked/not-evaluated status and no metrics.

## Application Integration and Privacy

`POST /analyze` continues to run the VADER sentiment baseline and existing lexical emotion detector. If a valid local fine-tuned checkpoint is available, the response additionally contains GoEmotions sigmoid scores and thresholded multi-label predictions; otherwise the lexical result remains active. Existing six-label response fields and history remain available. Transformer predictions, model information, and baseline comparison are stored in optional JSON metadata.

The analysis form requires explicit consent because the existing workflow persists original text in the authenticated user's history. Saved records remain user-isolated and can be deleted. Emotion labels are estimates of language, not facts about a person; this is not a medical or clinical assessment and must not be used for high-impact decisions. GoEmotions is Reddit-domain English data and has class imbalance; distribution shift, annotation subjectivity, rare-class performance, and uncertainty remain limitations. The application does not currently encrypt stored journal text at the application layer, so deploy only with appropriate database access controls and retention practices.

## Verification Performed

- Existing Milestone 1 baseline before changes: 29 tests passed.
- Current full backend suite: 47 tests passed, including mocked multi-label inference, no-label fallback, authenticated metadata persistence, dashboard aggregation, and OpenAPI schema coverage.
- Frontend API-client tests: 2 passed; production build passed.
- EDA completed on all cached splits with zero invalid records and split-ID overlap.
- DistilBERT base architecture loaded locally and produced finite 28-label logits; the output head was newly initialized, so this is not a trained prediction result.
- Vite reports a bundle-size advisory above 500 kB (641.85 kB minified JavaScript bundle).
- The application integration tests use isolated SQLite. A live MySQL connection was not checked during the latest implementation pass.
- The API does not load or generate model weights in automated tests; the BERT/DistilBERT directories remain smoke-run checkpoints and are not promoted.

## Screenshots

No screenshots of trained-model results are included because there is no trained checkpoint. Capture the application after local setup and use only actual model output; do not present a base model's randomly initialized classification head as trained results.