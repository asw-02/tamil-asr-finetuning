"""Shared manifests and metrics for Tamil ASR fine-tuning."""
import json
import math
import os
from pathlib import Path

from benchmark_asr import distance, normalize

ROOT = Path(os.environ.get("ASR_DATA_ROOT", "tamil_data"))
PUBLIC_DATA = ROOT / "training_data" / "public_tamil_v1"
RATE = 16000


def load_split(dataset, split):
    dataset = dataset.resolve()
    rows = []
    with (dataset / f"{split}.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            entry = json.loads(line)
            audio = (dataset / entry["audio_filepath"]).resolve()
            if not audio.is_relative_to(dataset) or not audio.is_file():
                raise ValueError(f"Invalid audio path in {split}: {audio}")
            if entry["lang"] != "ta" or not entry["text"].strip() or not 0.5 <= entry["duration"] <= 25:
                raise ValueError(f"Invalid Tamil training entry: {entry['id']}")
            rows.append({**entry, "audio_filepath": str(audio)})
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"Empty split or duplicate IDs: {split}")
    return rows


def load_data(dataset):
    train, validation = (load_split(dataset, split) for split in ("train", "validation"))
    if {row["pcm_sha256"] for row in train} & {row["pcm_sha256"] for row in validation}:
        raise ValueError("Training and validation audio overlap")
    return train, validation


def read_audio(path):
    import soundfile as sf

    signal, sample_rate = sf.read(path, dtype="float32")
    if sample_rate != RATE or signal.ndim != 1 or signal.size == 0:
        raise ValueError(f"Expected nonempty 16 kHz mono audio: {path}")
    return signal


def error_counts(reference, hypothesis):
    ref, hyp = normalize(reference), normalize(hypothesis)
    words, other_words = ref.split(), hyp.split()
    chars, other_chars = ref.replace(" ", ""), hyp.replace(" ", "")
    return distance(words, other_words), len(words), distance(chars, other_chars), len(chars)


def error_rates(counts):
    words_wrong, words, chars_wrong, chars = counts
    return {"wer": 100 * words_wrong / words if words else math.nan,
            "cer": 100 * chars_wrong / chars if chars else math.nan}


def ensure_empty_folder(path):
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(f"Choose a new output directory: {path}")
