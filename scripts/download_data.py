"""Download the ULB credit card fraud dataset (284,807 transactions) and verify its checksum.

Source: the public copy used by the TensorFlow tutorials, identical to Kaggle `mlg-ulb/creditcardfraud`.
"""

import hashlib
import sys
import urllib.request
from pathlib import Path

URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
SHA256 = "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"
DEST = Path(__file__).resolve().parents[1] / "data" / "creditcard.csv"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    DEST.parent.mkdir(exist_ok=True)
    if DEST.exists() and sha256(DEST) == SHA256:
        print(f"{DEST} already present and verified")
        return 0
    print(f"downloading {URL} (~150 MB)")
    urllib.request.urlretrieve(URL, DEST)
    got = sha256(DEST)
    if got != SHA256:
        print(f"checksum mismatch: {got}", file=sys.stderr)
        return 1
    print(f"saved and verified: {DEST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
