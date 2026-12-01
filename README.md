# Amazon ML Challenge 2025 — Smart Product Pricing

Multimodal product-price prediction solution developed by **Team Batch_Normalisation** for Amazon ML Challenge 2025.

## Team

- Amulya Jain
- Naman Chanana
- Himanshu Pokhriyal
- Narind Verma

**Recorded competition result:** Rank **1565**.

> This repository preserves and modernizes the team's original challenge solution. The original repository history and MIT copyright attribution to Amulya Jain are retained.

## Problem

Predict product prices using:

- `catalog_content` — product title, description and product information
- `image_link` — product image
- engineered catalog features
- visual embeddings

The competition metric is **SMAPE (Symmetric Mean Absolute Percentage Error)**.

## Solution

The final pipeline combines two modalities.

### Text branch

Product catalog text is:

1. cleaned and tokenized;
2. mapped through a learned embedding layer;
3. processed by a bidirectional LSTM;
4. aggregated using learned attention.

### Visual and numeric branch

Product images are processed using an ImageNet-pretrained **ResNet101** feature extractor.

Each image produces a **2048-dimensional embedding**.

These embeddings are combined with engineered catalog features such as:

- extracted product weight/value;
- pack size;
- encoded unit information.

### Multimodal fusion

The text representation and numeric/image representation are concatenated and passed through a dense regression head.

The model predicts **log-transformed price**, with predictions converted back to the original price scale for evaluation and submission.

## Model architecture

Default training configuration:

| Component               |          Value |
| ----------------------- | -------------: |
| Vocabulary limit        |         12,000 |
| Text embedding          |            256 |
| BiLSTM hidden size      |            128 |
| Numeric hidden size     |            128 |
| Maximum sequence length |            150 |
| Image encoder           |      ResNet101 |
| Image feature dimension |          2,048 |
| Target                  | `log1p(price)` |
| Evaluation              |          SMAPE |

The canonical model implementation is:

```text
smart_pricing/model.py
```

## Repository structure

```text
Amazon-ML-Challenge-2025/
├── smart_pricing/
│   ├── __init__.py
│   ├── config.py
│   └── model.py
│
├── training/
│   ├── __init__.py
│   └── train.py
│
├── evaluation/
│   └── __init__.py
│
├── scripts/
│   ├── download_images.py
│   ├── generate_embeddings.py
│   └── image_downloader.py
│
├── utils/
│   ├── __init__.py
│   └── image_utils.py
│
├── tests/
│   └── test_model.py
│
├── notebooks/
│   └── eda.ipynb
│
├── architecture/
│   ├── architecture_overview.png
│   └── Smart Pricing.pdf
│
├── dataset/
│   ├── train.csv
│   ├── test.csv
│   ├── sample_test.csv
│   └── sample_test_out.csv
│
├── docs/
├── best_model.pt
├── submission.csv
├── pyproject.toml
├── requirements.txt
├── LICENSE
└── README.md
```

## Trained checkpoint

The repository includes:

```text
best_model.pt
```

This is a real PyTorch training checkpoint containing at least:

- model state;
- optimizer state;
- gradient-scaler state;
- selected epoch;
- best validation SMAPE recorded during training.

The checkpoint is approximately **47 MB**.

Published checkpoint: https://doi.org/10.34740/kaggle/m/797557

The original checkpoint predates the repository modernization and is not fully self-describing: preprocessing vocabulary, feature schema, scaler and calibration parameters were not embedded in the checkpoint.

For that reason, the original preprocessing pipeline should be preserved when reproducing inference.

## Image embeddings

Generate image embeddings with:

```bash
python scripts/generate_embeddings.py
```

The pipeline uses ImageNet-pretrained ResNet models and defaults to **ResNet101 on GPU**, producing 2048-dimensional image representations.

The generated files are:

```text
embeddings_columns_train.csv
embeddings_columns_test.csv
```

A Kaggle copy of these precomputed features is maintained separately to avoid requiring users to regenerate all image embeddings.

## Training

Install the complete environment:

```bash
pip install -r requirements.txt
```

Run training from the repository root:

```bash
python -m training.train
```

Full training can be computationally expensive.

The modernization of this repository does **not** require or perform a new training run.

## Testing

For development:

```bash
pip install -e ".[dev]"
pytest -v
```

The automated tests use a tiny synthetic model and do not train the competition model.

GitHub Actions runs these checks automatically.

## Submission

The repository preserves the generated competition submission:

```text
submission.csv
```

with:

```text
sample_id,price
```

## Dataset

The original challenge data contains:

| Column            | Description                                        |
| ----------------- | -------------------------------------------------- |
| `sample_id`       | Unique product/sample identifier                   |
| `catalog_content` | Product catalog text                               |
| `image_link`      | Product image URL                                  |
| `price`           | Training target; absent from competition test data |


**Kaggle Dataset:** Amazon ML Challenge 2025 | ResNet Features
**Dataset DOI:** https://doi.org/10.34740/kaggle/dsv/13369040

**Kaggle Model:** Amazon Smart Pricing | Attention BiLSTM
**Model DOI:** https://doi.org/10.34740/kaggle/m/797557

Precomputed ResNet embeddings and challenge data used by the solution are also maintained in the associated Kaggle dataset.

## Attribution

This project was developed by **Team Batch_Normalisation**:

- Amulya Jain
- Himanshu Pokhriyal
- Narind Verma
- Naman Chanana

The repository originated from:

https://github.com/AmulyaJain2004/Amazon-ML-Challenge-2025

The maintained repository is:

https://github.com/Rishy-09/Amazon-ML-Challenge-2025

The original Git history and authorship are intentionally preserved.

## Project status

This repository contains a historical competition solution that has subsequently been reorganized for clearer reuse, testing and documentation.

The modernization focuses on:

- preserving the trained checkpoint;
- consolidating the canonical model architecture;
- removing obsolete duplicate scripts;
- improving reproducibility;
- adding lightweight automated tests and CI;
- documenting the image-embedding pipeline;
- retaining original team attribution.

No new competition result or retrained checkpoint is claimed by the modernization.

## License

The repository is distributed under the existing **MIT License**.

Original copyright attribution is retained in [`LICENSE`](LICENSE).
