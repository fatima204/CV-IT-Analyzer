import hashlib
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
RAW = Path(r"E:\Dokumente\Fatima FH SDE\Semester 3\Deep Learning\CV Analyzer\CV-IT-Analyzer\data\raw\train.csv")
TEXT_COL, ROLE_COL = "Text", "Category"  # adjust after inspection
OUT = Path(r"E:\Dokumente\Fatima FH SDE\Semester 3\Deep Learning\CV Analyzer\CV-IT-Analyzer\data\processed")
MIN_PER_ROLE = 40                       # drop roles that are too small to split

# Fill in after the first run, from the printed category list
IT_ROLES = [
    "Java Developer", "Python Developer", "DotNet Developer", "React Developer",
    "Web Designing", "SQL Developer", "Database", "ETL Developer",
    "Data Science", "DevOps", "Network Security Engineer",
    "SAP Developer", "Testing", "Blockchain",
]


def clean_text(text: str) -> str:
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"[^\w\s\+\#\.]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()


def main():
    df = pd.read_csv(RAW).rename(columns={TEXT_COL: "text", ROLE_COL: "role"})
    df = df.dropna(subset=["text", "role"])

    if not IT_ROLES:
        print("Categories:\n", df["role"].value_counts())
        print("\nSet IT_ROLES at the top of the script, then run again.")
        return

    df = df[df["role"].isin(IT_ROLES)].copy()
    n_raw = len(df)
    df["text"] = df["text"].astype(str).map(clean_text)
    df = df.drop_duplicates(subset="text")
    print(f"{n_raw} rows -> {len(df)} unique CVs")

    counts = df["role"].value_counts()
    keep = counts[counts >= MIN_PER_ROLE].index
    dropped = sorted(set(counts.index) - set(keep))
    if dropped:
        print("Dropped (too few CVs):", dropped)
    df = df[df["role"].isin(keep)].reset_index(drop=True)
    df["id"] = df.index
    print(df["role"].value_counts())

    train, temp = train_test_split(
        df, test_size=0.30, stratify=df["role"], random_state=SEED
    )
    val, test = train_test_split(
        temp, test_size=0.50, stratify=temp["role"], random_state=SEED
    )

    OUT.mkdir(parents=True, exist_ok=True)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        path = OUT / f"{name}.csv"
        part.to_csv(path, index=False, lineterminator="\n")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
        print(f"{name}: {len(part)} rows, sha256={digest}")


if __name__ == "__main__":
    main()