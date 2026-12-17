"""Prepare shared 16 kHz Tamil manifests from FLEURS and OpenSLR 65 archives."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import shutil
import tarfile
import tempfile
import unicodedata
import wave
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

from finetuning.common import ROOT

RATE = 16000
FLEURS_REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
TAMIL = re.compile(r"[\u0b80-\u0bff]")


def clean_text(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def text_key(text):
    return "".join(char for char in clean_text(text).casefold() if unicodedata.category(char)[0] in "LMN")


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def pcm_hash(pcm):
    return hashlib.sha256(pcm).hexdigest()


def benchmark_keys(root):
    hashes, texts = set(), set()
    for dataset in ("clean_audio", "predigt_audio"):
        folder = root / "test_data" / dataset
        for row in read_jsonl(folder / "manifest.jsonl"):
            with wave.open(str(folder / row["audio_path"]), "rb") as audio:
                if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (RATE, 1, 2):
                    raise ValueError("Unexpected benchmark WAV format")
                hashes.add(pcm_hash(audio.readframes(audio.getnframes())))
            texts.add(text_key(row["reference_text"]))
    return hashes, texts


def index_file(path, source):
    entries = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for line in csv.reader(handle, delimiter="\t", quoting=csv.QUOTE_NONE if source == "openslr65" else csv.QUOTE_MINIMAL):
            if not line:
                continue
            if source == "fleurs":
                sentence, name, text, *_ = line
                item = (sentence, text)
            else:
                name, text = line
                item = (name, text)
            name = PurePosixPath(name).stem
            if name in entries and entries[name] != item:
                raise ValueError(f"Conflicting transcripts in {path} for {name}")
            entries[name] = item
    return entries


def fleurs_records(root, split):
    index = index_file(root / f"{split}.tsv", "fleurs")
    with tarfile.open(root / "audio" / f"{split}.tar.gz", "r|gz") as archive:
        for member in archive:
            path = PurePosixPath(member.name)
            if member.isfile() and path.suffix.lower() == ".wav" and path.stem in index:
                with archive.extractfile(member) as wav:
                    sentence, text = index.pop(path.stem)
                    yield path.stem, sentence, text, wav.read()
    if index:
        raise ValueError(f"{len(index)} indexed clips missing from FLEURS {split}")


def slr_records(root, subset):
    index = index_file(root / f"line_index_{subset}.tsv", "openslr65")
    with zipfile.ZipFile(root / f"ta_in_{subset}.zip") as archive:
        for member in archive.infolist():
            path = PurePosixPath(member.filename)
            if path.suffix.lower() == ".wav" and path.stem in index:
                sentence, text = index.pop(path.stem)
                yield path.stem, sentence, text, archive.read(member)
    if index:
        raise ValueError(f"{len(index)} indexed clips missing from OpenSLR 65 {subset}")


def audio_pcm(payload):
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    with sf.SoundFile(io.BytesIO(payload)) as audio:
        seconds = len(audio) / audio.samplerate
        if not 0.5 <= seconds <= 25:
            return None
        if audio.samplerate == RATE and audio.channels == 1 and audio.subtype == "PCM_16":
            return audio.read(dtype="int16").astype("<i2", copy=False).tobytes()
        original_rate = audio.samplerate
        samples = audio.read(dtype="float32", always_2d=True).mean(axis=1)
    if original_rate != RATE:
        divisor = math.gcd(original_rate, RATE)
        samples = resample_poly(samples, RATE // divisor, original_rate // divisor)
    return np.clip(np.rint(samples * 32768), -32768, 32767).astype("<i2").tobytes()


def write_wav(path, pcm):
    with wave.open(str(path), "wb") as audio:
        audio.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        audio.writeframes(pcm)


def prepare(root, output):
    if output.exists():
        raise FileExistsError(output)
    raw = root / "training_data" / "public_sources"
    fleurs = raw / "fleurs" / "data" / "ta_in"
    slr = raw / "openslr65"
    benchmark_hashes, benchmark_texts = benchmark_keys(root)
    seen_audio = set(benchmark_hashes)
    validation_texts = set()
    validation_ids = set()
    rows = defaultdict(list)
    skipped = Counter()
    batches = (
        ("validation", "fleurs", fleurs_records(fleurs, "dev")),
        ("train", "fleurs", fleurs_records(fleurs, "train")),
        ("train", "openslr65", slr_records(slr, "female")),
        ("train", "openslr65", slr_records(slr, "male")),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".prepare-tamil-", dir=output.parent) as temporary:
        folder = Path(temporary) / output.name
        for split, corpus, records in batches:
            target = folder / "audio" / split / corpus
            target.mkdir(parents=True, exist_ok=True)
            before = len(rows[split])
            for key, sentence, text, payload in records:
                if not re.fullmatch(r"[\w-]+", key):
                    raise ValueError(f"Unexpected audio ID: {key!r}")
                label = clean_text(text)
                comparable = text_key(label)
                if not TAMIL.search(label):
                    skipped[f"{split}/{corpus}/non_tamil_text"] += 1
                    continue
                if comparable in benchmark_texts or (split == "train" and (
                    comparable in validation_texts or (corpus, sentence) in validation_ids
                )):
                    skipped[f"{split}/{corpus}/overlap_text"] += 1
                    continue
                pcm = audio_pcm(payload)
                if not pcm or not 0.5 <= len(pcm) / (2 * RATE) <= 25:
                    skipped[f"{split}/{corpus}/duration"] += 1
                    continue
                if not any(pcm):
                    skipped[f"{split}/{corpus}/silent"] += 1
                    continue
                fingerprint = pcm_hash(pcm)
                if fingerprint in seen_audio:
                    skipped[f"{split}/{corpus}/duplicate_audio"] += 1
                    continue
                seen_audio.add(fingerprint)
                if split == "validation":
                    validation_texts.add(comparable)
                    validation_ids.add((corpus, sentence))
                path = target / f"{key}.wav"
                if path.exists():
                    raise ValueError(f"Duplicate audio ID: {key}")
                write_wav(path, pcm)
                rows[split].append({
                    "id": f"{corpus}_{key}",
                    "audio_filepath": path.relative_to(folder).as_posix(),
                    "duration": len(pcm) / (2 * RATE),
                    "text": label,
                    "lang": "ta",
                    "source": corpus,
                    "sentence_id": sentence,
                    "pcm_sha256": fingerprint,
                })
            print(f"{split}/{corpus}: {len(rows[split]) - before} WAVs", flush=True)
        summary = {"fleurs_revision": FLEURS_REVISION, "sample_rate": RATE, "splits": {}, "skipped": dict(skipped)}
        for split, entries in rows.items():
            if not entries:
                raise ValueError(f"Empty split {split}")
            with (folder / f"{split}.jsonl").open("w", encoding="utf-8") as manifest:
                for row in entries:
                    manifest.write(json.dumps(row, ensure_ascii=False) + "\n")
            summary["splits"][split] = {
                corpus: {"clips": len(subset), "hours": round(sum(r["duration"] for r in subset) / 3600, 4)}
                for corpus in sorted({row["source"] for row in entries})
                if (subset := [row for row in entries if row["source"] == corpus])
            }
        shutil.copyfile(slr / "LICENSE", folder / "OPENSLR65-LICENSE.txt")
        (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        verify(root, folder)
        os.rename(folder, output)


def verify(root, folder):
    seen, texts = benchmark_keys(root)
    validation = set()
    for split in ("validation", "train"):
        rows = read_jsonl(folder / f"{split}.jsonl")
        if not rows or len({row["id"] for row in rows}) != len(rows):
            raise ValueError(f"Empty split or duplicate IDs in {split}")
        for row in rows:
            path = folder / row["audio_filepath"]
            with wave.open(str(path), "rb") as audio:
                if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (RATE, 1, 2):
                    raise ValueError(f"Unexpected audio format: {path}")
                if audio.getnframes() / RATE != row["duration"]:
                    raise ValueError(f"Duration mismatch: {path}")
                fingerprint = pcm_hash(audio.readframes(audio.getnframes()))
            key = text_key(row["text"])
            if fingerprint != row["pcm_sha256"] or fingerprint in seen or key in texts:
                raise ValueError(f"Invalid or overlapping training example: {path}")
            if split == "validation":
                validation.add(key)
            elif key in validation:
                raise ValueError(f"Validation transcript appears in training: {path}")
            seen.add(fingerprint)
        print(f"Verified {split}: {len(rows)} clips, {sum(row['duration'] for row in rows) / 3600:.3f} hours", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "verify"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.root / "training_data" / "public_tamil_v1"
    if args.action == "prepare":
        prepare(args.root, output)
    else:
        verify(args.root, output)


if __name__ == "__main__":
    main()
