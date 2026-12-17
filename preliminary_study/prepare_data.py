"""Step 1: extract the Adaptive-RAG processed datasets and print corpus statistics."""
import tarfile
import urllib.request
from trustrag.config import ROOT, DATA_DIR, DATASETS
from trustrag.data import load_split, build_corpus

URL = "https://github.com/starsuzi/Adaptive-RAG/raw/main/processed_data.tar.gz"


def main():
    tar_path = ROOT / "data" / "processed_data.tar.gz"
    tar_path.parent.mkdir(exist_ok=True)
    if not tar_path.exists():
        print("Downloading", URL)
        urllib.request.urlretrieve(URL, tar_path)
    if not DATA_DIR.exists():
        with tarfile.open(tar_path) as t:
            t.extractall(ROOT / "data")

    print(f"{'dataset':18}{'dev':>6}{'test':>6}{'corpus passages':>18}")
    for ds in DATASETS:
        print(f"{ds:18}{len(load_split(ds, 'dev')):>6}{len(load_split(ds, 'test')):>6}"
              f"{len(build_corpus(ds)):>18}")

    ex = load_split("hotpotqa", "test")[0]
    print("\nSample:", ex["question"], "->", ex["golds"])


if __name__ == "__main__":
    main()
