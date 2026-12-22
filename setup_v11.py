"""Install the pinned V11 E3 Sermon Only release after Hugging Face approval."""
import hashlib
import os
from pathlib import Path

REPO = "Asw02/SriLankanTamilChristianSermon-ASR"
REV = "f4bd8f1885658f335b2cea730a4280cd20f71697"
ROOT = Path(os.getenv("SERMON_V11_DIR", Path(__file__).resolve().parent / ".models/indic-v11-sermon")).resolve()
HASHES = {
    "model.onnx": "d5bf25ea64a366a608fa41662bad7cc806552fc8b60e8d057561836e86f2222a",
    "tokenizer.model": "c5ecae28fd2727fd2817070af26ace86b25bb98b9282bc255a8383a9fe8954f9",
    "decoder/model.arpa": "80a5a7983fc219093f8b834e57761481e1755a6e41b5e19b8969ebe64e887070",
    "portable_beam.py": "5aa5c8eea28f7d6c8f0804d00c6f67947d4a2d4a6a2d24265e9edf92baa598d5",
    "inference.py": "9d8b6076bf79775b0a5036a47c62fcabb84172d9323000b80ef79595ace0da13",
    "transcribe.py": "12256dede7034519921f1388f3e00e92cb2a3bdf299b7778b71d4f32b71fb37c",
    "examples/transcribe.py": "e963523b6f6f0fc422cfa17b5f1a779c571a81329beebb4bc3c35eda206d229c",
    "requirements.txt": "04d0290dd2e9c15cc6301e8def3c9cced757bc5e75997fa6e260d930bb120649",
    "LICENSE.md": "6bce64d60ed77f92456f312be156a1fc0da11bfd0c9027d753503d1001e5394b",
    "THIRD_PARTY_NOTICES.md": "3d887150247d147b05f1bdfb7a064785005562c18ccd8229a90a0e42140926d0",
    "ACCESS.md": "e1381beb404ebc740f9c55abf7bd909161efacda865704b5abbad635d0a78255",
}


def valid(path, expected):
    if not path.is_file():
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == expected


def install():
    if (ROOT / "decoder/profiles.json").exists():
        raise SystemExit("Use a separate directory for Sermon Only. Keep the old Auto installation intact.")
    for name, expected in HASHES.items():
        path = ROOT / name
        if valid(path, expected):
            continue
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import GatedRepoError, LocalTokenNotFoundError
        try:
            hf_hub_download(REPO, name, revision=REV, local_dir=ROOT, token=True,
                            force_download=path.exists())
        except (GatedRepoError, LocalTokenNotFoundError):
            raise SystemExit(f"Request access at https://huggingface.co/{REPO} and run hf auth login.") from None
        if not valid(path, expected):
            raise SystemExit(f"Checksum mismatch: {name}")
    print("Verified V11 E3 Sermon Only:", ROOT)


if __name__ == "__main__":
    install()
