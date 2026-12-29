import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

SEED = 42
DATA_DIR = Path("data/processed")
RESULTS_PATH = Path("results/svm_baseline.json")
MODEL_PATH = Path("models/svm_baseline.joblib")

TEXT_COL = "text"
LABEL_COL = "role"


def compute_ranking_metrics(y_true: np.ndarray, scores: np.ndarray, classes: np.ndarray):
    """Compute Top-3 Accuracy and Mean Reciprocal Rank (MRR) from decision_function scores."""
    # Sort class indices in descending order of score for each sample
    ranked_indices = np.argsort(-scores, axis=1)
    class_to_idx = {c: i for i, c in enumerate(classes)}

    top3_hits = 0
    reciprocal_ranks = []

    for i, true_label in enumerate(y_true):
        true_idx = class_to_idx[true_label]
        # Rank is 1-based position of the true class
        rank = int(np.where(ranked_indices[i] == true_idx)[0][0]) + 1
        if rank <= 3:
            top3_hits += 1
        reciprocal_ranks.append(1.0 / rank)

    return top3_hits / len(y_true), float(np.mean(reciprocal_ranks))


def evaluate(pipeline: Pipeline, df: pd.DataFrame, split_name: str):
    X = df[TEXT_COL].fillna("")
    y = df[LABEL_COL].to_numpy()

    preds = pipeline.predict(X)
    scores = pipeline.decision_function(X)
    classes = pipeline.classes_

    acc = float(accuracy_score(y, preds))
    macro_f1 = float(f1_score(y, preds, average="macro"))
    top3_acc, mrr = compute_ranking_metrics(y, scores, classes)

    print(f"\n=== {split_name.upper()} ===")
    print(f"Accuracy : {acc:.4f}")
    print(f"Macro-F1 : {macro_f1:.4f}")
    print(f"Top-3 Acc: {top3_acc:.4f}")
    print(f"MRR      : {mrr:.4f}")

    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "top3_accuracy": round(top3_acc, 4),
        "mrr": round(mrr, 4),
    }


def show_top_features(pipeline: Pipeline, n: int = 8):
    """Print top TF-IDF terms per role to help spot template noise (e.g. 'jessica claire')."""
    vec: TfidfVectorizer = pipeline.named_steps["tfidf"]
    clf: LinearSVC = pipeline.named_steps["svm"]
    feature_names = np.array(vec.get_feature_names_out())

    print("\n=== TOP TF-IDF FEATURES PER ROLE ===")
    for i, role in enumerate(clf.classes_):
        top_idx = np.argsort(clf.coef_[i])[-n:][::-1]
        terms = ", ".join(feature_names[top_idx])
        print(f"  {role:<26}: {terms}")


def show_sample_ranking(pipeline: Pipeline, df: pd.DataFrame, role: str = "Java Developer", top_k: int = 5):
    classes = list(pipeline.classes_)
    if role not in classes:
        role = classes[0]

    role_idx = classes.index(role)
    scores = pipeline.decision_function(df[TEXT_COL].fillna(""))[:, role_idx]
    top_indices = np.argsort(-scores)[:top_k]

    print(f"\n=== SAMPLE RANKING FOR '{role}' (TOP {top_k} IN TEST) ===")
    for rank, idx in enumerate(top_indices, start=1):
        true_label = df.iloc[idx][LABEL_COL]
        score = scores[idx]
        snippet = df.iloc[idx][TEXT_COL][:90].replace("\n", " ")
        print(f"  {rank}. [score={score:+.3f}] true={true_label:<22} | {snippet}...")


def main():
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    val_df = pd.read_csv(DATA_DIR / "val.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")

    # Baseline TF-IDF + Linear SVM pipeline
    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.95,
                    sublinear_tf=True,
                ),
            ),
            (
                "svm",
                LinearSVC(
                    C=1.0,
                    class_weight="balanced",
                    random_state=SEED,
                ),
            ),
        ]
    )

    pipeline.fit(train_df[TEXT_COL].fillna(""), train_df[LABEL_COL])

    val_metrics = evaluate(pipeline, val_df, "val")
    test_metrics = evaluate(pipeline, test_df, "test")

    # Print per-role breakdown on test set (useful for checking Blockchain / React / SQL overlaps)
    print("\n=== TEST CLASSIFICATION REPORT ===")
    test_preds = pipeline.predict(test_df[TEXT_COL].fillna(""))
    print(classification_report(test_df[LABEL_COL], test_preds, digits=3))

    show_top_features(pipeline, n=8)
    show_sample_ranking(pipeline, test_df, role="Java Developer", top_k=5)

    # Save model (gitignored)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)

    # Save metrics JSON (committed)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    results = {
        "model": "TF-IDF + LinearSVC",
        "seed": SEED,
        "params": {
            "ngram_range": [1, 2],
            "min_df": 2,
            "max_df": 0.95,
            "sublinear_tf": True,
            "C": 1.0,
            "class_weight": "balanced",
        },
        "val": val_metrics,
        "test": test_metrics,
    }
    RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved metrics to {RESULTS_PATH}")
    print(f"Saved model   to {MODEL_PATH}")


if __name__ == "__main__":
    main()