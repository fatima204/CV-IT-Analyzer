import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download, list_repo_files

REPO = "ahmedheakl/resume-atlas"
RAW = Path("data/raw")
RAW.mkdir(parents=True, exist_ok=True)

files = [f for f in list_repo_files(REPO, repo_type="dataset") if f.endswith(".csv")]
print("CSV files in repo:", files)

for f in files:
    cached = hf_hub_download(REPO, filename=f, repo_type="dataset")
    shutil.copy(cached, RAW / Path(f).name)
    print("Saved", RAW / Path(f).name)