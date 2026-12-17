# CV Analyzer for IT Roles

Rank CVs for a chosen IT role. The user picks a role (e.g. "Java Developer"), and the system sorts candidate CVs by how well they fit that role.

Course project, Deep Learning (FH SDE, Semester 3).

## Models

| Type | Model | Ranking score |
|---|---|---|
| Baseline | TF-IDF + linear SVM | `decision_function` score of the selected role |
| Deep learning | DistilBERT (`distilbert-base-uncased`) | Softmax probability of the selected role |

All models are trained and evaluated on the **same fixed splits** (see Data).

## Data

- **Source:** [ahmedheakl/resume-atlas](https://huggingface.co/datasets/ahmedheakl/resume-atlas) (Hugging Face), 13,389 resumes, 43 categories. Check the dataset card for the license.
- **Subset:** 14 IT roles: Java Developer, Python Developer, DotNet Developer, React Developer, Web Designing, SQL Developer, Database, ETL Developer, Data Science, DevOps, Network Security Engineer, SAP Developer, Testing, Blockchain.
- **Preparation:** filter to IT roles, clean text, remove duplicates (3,918 rows became 3,424 unique CVs), drop roles with fewer than 40 CVs.
- **Splits:** stratified 70/15/15, seed 42.

| File | Rows | sha256 (first 12 characters) |
|---|---|---|
| `data/processed/train.csv` | 2396 | `sha256=123cf974d248` |
| `data/processed/val.csv` | 514 | `sha256=ebd4c81d5a35` |
| `data/processed/test.csv` | 514 | `sha256=806efac34ab7` |

The hashes come from the output of `python src/prepare_data.py`. Compare them after cloning to confirm that you have identical data.

**Known limitations:** Blockchain (43 CVs) and React Developer (108 CVs) are small, so their per-role scores are noisy. SQL Developer, Database and ETL Developer overlap strongly, so confusion between them is expected.

## Project structure

```
cv-analyzer/
├── data/
│   ├── raw/             # raw download (not required, see below)
│   └── processed/       # train.csv, val.csv, test.csv (committed)
├── src/
│   ├── download_data.py # downloads the raw dataset from Hugging Face
│   ├── inspect_data.py  # prints columns and category counts
│   ├── prepare_data.py  # cleaning, dedup, fixed splits
│   ├── train_svm.py     # TF-IDF + SVM baseline
│   └── train_sbert.py   # (planned) SBERT
├── results/             # metrics as JSON (committed)
├── models/              # saved models (not committed)
├── requirements.txt
└── README.md
```

## Setup

Python **3.11** is recommended (3.10 to 3.12 work). Everyone on the team should use the same version.

```powershell
git clone https://github.com/<user>/cv-analyzer.git
cd cv-analyzer
python -m venv .venv
.venv\Scripts\Activate.ps1          # macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Verify the installation:

```bash
python -c "import pandas, sklearn, torch, sentence_transformers, transformers; print('OK')"
```

## Usage

The processed splits are already in the repo, so you can **skip the data steps** and start training:

```bash
python src/train_svm.py
```

This prints accuracy, macro-F1 and top-3 accuracy for val and test, writes `results/svm_baseline.json`, and shows a sample ranking.

To rebuild the data from scratch (only if the team agrees on a new data version):

```bash
python src/download_data.py
python src/inspect_data.py
python src/prepare_data.py
```

## Team rules

1. **Do not regenerate the splits** unless the team agrees. If you do, commit with the message `data vN` and update the hashes above.
2. Train on `train.csv`, tune on `val.csv`, and use `test.csv` **only for the final evaluation**.
3. Use seed **42** everywhere, including `torch.manual_seed(42)`.
4. Save results as JSON in `results/` (`svm_baseline.json`, `sbert.json`, `distilbert.json`) and commit them.
5. Do not commit model files (`models/` is in `.gitignore`).
6. Work on feature branches (`feature/sbert`, `feature/distilbert`) and merge into `main` via pull request.

## Evaluation

Metrics: accuracy, macro-F1, top-3 accuracy, and MRR (mean reciprocal rank) as the main ranking metric.

## Results

| Model | Val macro-F1 | Test macro-F1 | Test top-3 acc | Test MRR |
|---|---|---|---|---|
| TF-IDF + SVM | | | | |
| DistilBERT | | | | |

## Notes

- DistilBERT fine-tuning is slow on CPU. Use a GPU machine or Google Colab.
- SBERT models truncate input at about 256 tokens. For long CVs, split into chunks and average the embeddings.
- The dataset contains template placeholders (e.g. generic names such as "jessica claire"). They are noise, so watch out for them in the top TF-IDF features.