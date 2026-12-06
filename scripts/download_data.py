"""Download the pinned six-benchmark archive for prepare_experiment."""

from pathlib import Path
from urllib.request import urlopen

from scripts.preparation import sha256


FILES = (
    ("processed_data.tar.gz",
     "https://raw.githubusercontent.com/starsuzi/Adaptive-RAG/0c88670af8707667eb5c1163151bb5ce61b14acb/processed_data.tar.gz",
     "6482d1c567f7a9f169e96f01c1c5c85328026c8c8c88f2116f48482c2a1c7db9"),
)


def main():
    root = Path("data/upstream")
    root.mkdir(parents=True, exist_ok=True)
    for name, url, expected in FILES:
        path = root / name
        if path.exists():
            if sha256(path) != expected:
                raise ValueError(f"Existing {path} has an unexpected checksum; preserve it and investigate.")
            print(f"Verified existing {path}", flush=True)
            continue
        temporary = path.with_suffix(path.suffix + ".part")
        with urlopen(url, timeout=120) as response, temporary.open("wb") as target:
            while block := response.read(1024 * 1024):
                target.write(block)
        if sha256(temporary) != expected:
            raise ValueError(f"Checksum mismatch: {temporary}")
        temporary.rename(path)
        print(f"Downloaded and verified {path}", flush=True)


if __name__ == "__main__":
    main()
