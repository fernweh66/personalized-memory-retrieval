"""Download only pinned model data. No remote code or pickle files."""
import hashlib
from urllib.request import urlopen
from concurrent.futures import ThreadPoolExecutor
from .dataset import ROOT

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
FOLDER = ROOT/".cache"/"minilm"/REVISION
FILES = {
    "model.safetensors":"53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db",
    "config.json":"72b987fd805cfa2b58c4c8c952b274a11bfd5a00",
    "tokenizer.json":"cb202bfe2e3c98645018a6d12f182a434c9d3e02",
}
def valid(name,data):
    digest = (hashlib.sha256(data) if name.endswith(".safetensors")
              else hashlib.sha1(f"blob {len(data)}\0".encode()+data))
    return digest.hexdigest()==FILES[name]

def fetch(name):
    path=FOLDER/name
    if path.exists() and valid(name,path.read_bytes()):
        return
    for ref in (REVISION,"main",REVISION):
        try:
            with urlopen(f"https://huggingface.co/{MODEL}/resolve/{ref}/{name}",timeout=100) as f:
                data=f.read()
            if not valid(name,data):
                raise ValueError("unexpected file hash")
            path.write_bytes(data)
            print("Verified",name,len(data),flush=True)
            return
        except (OSError,ValueError) as exc:
            print(name,exc,flush=True)
    raise RuntimeError("Failed to obtain "+name)

def ensure_model():
    FOLDER.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(fetch,FILES))

if __name__=="__main__":
    ensure_model()
