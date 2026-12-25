"""Fetch the published CUPID benchmark, validating bytes before writing files."""
import hashlib
from pathlib import Path
from urllib.request import urlopen
from urllib.error import URLError
import time

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "cupid" / "raw"
REV = "f6e5fdae9b31f2b400d6ceb281a6a6760cc00309"
SHA256 = "6d68af09f7fbe52df0a3bd621604104696d0f481f166be5c06dd65bbb089aaae"
DATA = RAW / "test.parquet"
BASE = "https://huggingface.co/datasets/kixlab/CUPID/resolve"

def valid(name, data):
    if name == "test.parquet":
        return hashlib.sha256(data).hexdigest() == SHA256
    header = f"blob {len(data)}\0".encode()
    return hashlib.sha1(header + data).hexdigest() == "27e4ba4c5abb83e9951b3d5f5b00ca7652ae5c74"

def fetch(name):
    path = RAW / name
    if path.exists():
        if not valid(name, path.read_bytes()):
            raise ValueError(f"Unexpected local file {path}. Move it aside before retrying.")
        print("Verified local file:", path)
        return
    for version in (REV, "main", "main"):
        try:
            url = f"{BASE}/{version}/{name}"
            with urlopen(url, timeout=60) as response:
                data = response.read()
            if not valid(name, data):
                raise ValueError(f"Unexpected checksum for {name}")
            path.write_bytes(data)
            print("Downloaded and verified:", name, len(data), "bytes")
            return
        except (URLError, TimeoutError, ValueError) as exc:
            print(name, exc, flush=True)
            time.sleep(1)
    raise RuntimeError(f"Failed to fetch {name}")

if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    for filename in ("test.parquet", "README.md"):
        fetch(filename)
