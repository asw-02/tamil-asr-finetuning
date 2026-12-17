"""Convert local multilingual-tts/open-bible Tamil shards into the project's ASR format."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
import io
import json
import math
from pathlib import Path
import re
import time
import wave

import numpy as np
import pyarrow.parquet as pq
from scipy.signal import firwin, resample_poly
import soundfile as sf

from finetuning.prepare_public import RATE, ROOT, benchmark_keys, clean_text, pcm_hash, read_jsonl, text_key

SOURCE = "multilingual-tts/open-bible"
VERSION = "open_bible_tamil_v1"
URL = "https://huggingface.co/datasets/multilingual-tts/open-bible/viewer/Tamil"


def write(path, s):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(s, encoding="utf-8")
    tmp.replace(path)


def jsonl(path, rows):
    write(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


@lru_cache(maxsize=12)
def kernel(scale):
    return firwin(32 * scale + 1, 1 / scale, window=("kaiser", 8.6)).astype("float32")


def convert(row, shard, pos):
    text = clean_text(row["text"])
    book = row["book"]
    chapter, verse = int(row["chapter"]), int(row["verse"])
    slug = re.sub("[^a-z0-9]+", "_", book.lower()).strip("_")
    uid = f"open_bible_ta_{slug}_{chapter:03}_{verse:03}"
    path = f"audio/{shard:02}/{uid}.wav"
    audio = row["audio"]
    x, rate = sf.read(io.BytesIO(audio["bytes"]), dtype="float32", always_2d=True)
    if not x.size or not np.isfinite(x).all():
        raise ValueError(f"Invalid source PCM: {uid}")
    y = x.mean(axis=1) if x.shape[1] > 1 else x[:, 0]
    if rate != RATE:
        g = math.gcd(rate, RATE)
        up, down = RATE // g, rate // g
        y = resample_poly(y, up, down, window=kernel(max(up, down)))
    peak = float(np.max(np.abs(y)))
    pcm = np.rint(y * (32767 / max(1., peak))).astype("<i2").tobytes()
    record = dict(id=uid, audio_filepath=path, text=text, lang="ta", source="open_bible",
                  speaker=row["speaker_id"], book=book, chapter=chapter, verse=verse,
                  testament=row["testament"], duration=len(y) / RATE, pcm_sha256=pcm_hash(pcm),
                  source_audio=audio["path"], shard=shard, row_index=pos, source_rate=rate,
                  source_duration=row["duration_seconds"])
    if peak < .001:
        record["near_silence"] = True
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setparams((1, 2, RATE, len(y), "NONE", "not compressed"))
        w.writeframes(pcm)
    return record, buf.getvalue()


def shard_job(job):
    index, f, output = job
    manifest = output / "parts" / f"{index:02}.jsonl"
    if manifest.exists():
        return
    folder = output / "audio" / f"{index:02}"
    folder.mkdir(exist_ok=True)
    source = pq.ParquetFile(f, pre_buffer=True)
    rows = []
    start = time.monotonic()
    for batch in source.iter_batches(batch_size=64, use_threads=False):
        for i in range(batch.num_rows):
            raw = {name: col[i].as_py() for name, col in zip(batch.schema.names, batch.columns)}
            r, data = convert(raw, index, len(rows))
            p = output / r["audio_filepath"]
            p.write_bytes(data)
            rows.append(r)
    if len(rows) != source.metadata.num_rows:
        raise ValueError(f"Incomplete shard {f}")
    jsonl(manifest, rows)
    print(f"{index:02} {len(rows)} rows, {time.monotonic()-start:.1f} s", flush=True)


def inventory(root, out):
    src = root / "raw_data/tamil_bible_audio/parquet/Tamil"
    files = sorted(src.glob("train-*.parquet"))
    if not files or any(f.name != f"train-{k:05}-of-{len(files):05}.parquet" for k,f in enumerate(files)):
        raise ValueError("Missing or incomplete set of Parquet shards")
    source_info = [{"file":f.name, "size":f.stat().st_size, "mtime":f.stat().st_mtime_ns,
                    "rows":pq.read_metadata(f).num_rows} for f in files]
    marker = out / "source.json"
    if not out.exists():
        out.mkdir(parents=True)
        write(marker,json.dumps(source_info, indent=2))
    elif not marker.is_file() or json.loads(marker.read_text()) != source_info:
        raise FileExistsError(f"Existing output folder or input has changed: {out}")
    for name in ("parts", "audio"):
        (out/name).mkdir(exist_ok=True)
    return files, source_info



def protected(root):
    hashes, texts = benchmark_keys(root)
    clean = root / "test_data/clean_audio"
    references = read_jsonl(clean/"manifest.jsonl") + read_jsonl(clean/"review.jsonl")
    chapters = {int(r["chapter"]) for r in references}
    texts.update(text_key(r["reference_text"]) for r in references)
    for name in ("predigt_tamil_astra_v1", "predigt_tamil_v4", "public_tamil_v1"):
        path = root/"training_data"/name/"validation.jsonl"
        if path.exists():
            for r in read_jsonl(path):
                hashes.add(r["pcm_sha256"])
                texts.add(text_key(r["text"]))
    return chapters, hashes, texts


def materialize(root, out, meta):
    rows = []
    for i, part in enumerate(meta):
        group = read_jsonl(out/"parts"/f"{i:02}.jsonl")
        if len(group) != part["rows"] or any((r["shard"],r["row_index"]) != (i,k) for k,r in enumerate(group)):
            raise ValueError(f"Incomplete part {i}")
        rows.extend(group)
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Nonunique verse IDs")
    chapters, reserved, protected_text = protected(root)
    held = [r for r in rows if r["book"]=="Genesis" and r["chapter"] in chapters]
    protected_text.update(text_key(r["text"]) for r in held)
    reserved.update(r["pcm_sha256"] for r in held)
    data = {"train":[], "validation":[], "review":[], "held_out":held}
    eligible = []
    for r in rows:
        if r["book"]=="Genesis" and r["chapter"] in chapters:
            continue
        reason = None
        if not .5 <= r["duration"] <= 25:
            reason = "outside_0.5_to_25_seconds"
        elif not re.search("[஀-௿]",r["text"]) or re.search("[a-zA-Z]",r["text"]):
            reason = "non_tamil_or_empty"
        elif re.search(r"\d",r["text"]):
            reason = "number_needs_spoken_form"
        elif r.get("near_silence") or abs(r["duration"]-r["source_duration"])>.1:
            reason = "check_audio"
        elif r["pcm_sha256"] in reserved or text_key(r["text"]) in protected_text:
            reason = "protected_text_or_pcm"
        if reason:
            data["review"].append(dict(r,reason=reason))
        else:
            eligible.append(r)
    units = {(r["book"],r["chapter"]) for r in eligible}
    # Validation chapters are stable regardless of Parquet row order.
    order = sorted(units,key=lambda u:hashlib.sha256(f"open-bible-ta-v1/{u[0]}/{u[1]}".encode()).digest())
    validation = set(order[:max(1,round(.02*len(units)))])
    seen, val_texts = set(),set()
    for split in ("validation","train"):
        for r in eligible:
            if ((r["book"],r["chapter"]) in validation) != (split=="validation"):
                continue
            key = text_key(r["text"])
            if r["pcm_sha256"] in seen or key in val_texts:
                data["review"].append(dict(r,reason="duplicate_pcm_or_validation_text"))
                continue
            data[split].append(r)
            seen.add(r["pcm_sha256"])
            if split=="validation":
                val_texts.add(key)
    for split,records in data.items():
        records.sort(key=lambda r:r["id"])
        jsonl(out/(split+".jsonl"),records)
        write(out/(split+".tsv"),"".join(f"{r['id']}\t{r['text']}\n" for r in records))
    return data


def inspect_wav(out, r):
    with wave.open(str(out/r["audio_filepath"]),"rb") as wav:
        if (wav.getframerate(),wav.getnchannels(),wav.getsampwidth(),wav.getcomptype()) != (RATE,1,2,"NONE"):
            raise ValueError(r["audio_filepath"])
        size = wav.getnframes()
        pcm = wav.readframes(size)
        if size/RATE != r["duration"] or len(pcm)!=size*2 or pcm_hash(pcm)!=r["pcm_sha256"]:
            raise ValueError("Audio integrity: "+r["id"])


def check_part(job):
    f, out, i = job
    records = read_jsonl(out/"parts"/f"{i:02}.jsonl")
    original = pq.ParquetFile(f).read(columns=["book","chapter","verse","testament","speaker_id","text"]).to_pylist()
    names = {p.name for p in (out/"audio"/f"{i:02}").glob("*.wav")}
    if names != {Path(r["audio_filepath"]).name for r in records}:
        raise ValueError(f"WAV file inventory {i}")
    for r, src in zip(records, original, strict=True):
        if (r["text"],r["book"],r["chapter"],r["verse"],r["speaker"],r["testament"]) != (
            clean_text(src["text"]),src["book"],int(src["chapter"]),int(src["verse"]),src["speaker_id"],src["testament"]):
            raise ValueError(f"Parquet metadata mismatch {r['id']}")
        inspect_wav(out,r)
    print(f"Verified WAV and source text {i:02}",flush=True)
    return records


def stats(rows):
    seconds = sum(round(r["duration"]*RATE) for r in rows)/RATE
    return dict(clips=len(rows),seconds=seconds,hours=round(seconds/3600,5),
                words=sum(len(r["text"].split()) for r in rows),
                books=len(set(r["book"] for r in rows)),speakers=dict(Counter(r["speaker"] for r in rows)))


def verify(root,out,files,workers,follow_meta=None):
    def check(job):
        if follow_meta is not None:
            deadline=time.monotonic()+1800
            while not (out/"parts"/f"{job[2]:02}.jsonl").is_file():
                if time.monotonic()>deadline:
                    raise TimeoutError(f"Missing part {job[2]}")
                time.sleep(4)
        return check_part(job)
    with ThreadPoolExecutor(workers) as pool:
        groups=list(pool.map(check,[(f,out,i) for i,f in enumerate(files)]))
    if follow_meta is not None:
        materialize(root,out,follow_meta)
    rows=[r for group in groups for r in group]
    splits={key:read_jsonl(out/(key+".jsonl")) for key in ("train","validation","held_out","review")}
    index={r["id"]:r for r in rows}
    if len(index)!=len(rows) or Counter(r["id"] for records in splits.values() for r in records)!=Counter(index.keys()):
        raise ValueError("Missing or repeated source row")
    chapters, reserved, protected_text = protected(root)
    val_chapters=set()
    seen=set()
    protected_text.update(text_key(r["text"]) for r in splits["held_out"])
    reserved.update(r["pcm_sha256"] for r in splits["held_out"])
    for split in ("validation","train","held_out","review"):
        records=splits[split]
        tsv=(out/(split+".tsv")).read_text(encoding="utf8").splitlines()
        for r,line in zip(records,tsv,strict=True):
            if line!=r["id"]+"\t"+r["text"] or {k:v for k,v in r.items() if k!="reason"}!=index[r["id"]]:
                raise ValueError("Transcript mismatch: "+r["id"])
            if (r["book"]=="Genesis" and r["chapter"] in chapters)!=(split=="held_out"):
                raise ValueError("Reserved chapter mismatch")
            if split in ("held_out","review"):
                continue
            unit=(r["book"],r["chapter"])
            if r["lang"]!="ta" or not .5<=r["duration"]<=25 or not r["text"] or re.search(r"[a-zA-Z0-9]",r["text"]):
                raise ValueError("Invalid training entry: "+r["id"])
            if r["pcm_sha256"] in reserved or r["pcm_sha256"] in seen or text_key(r["text"]) in protected_text:
                raise ValueError("Held-out or repeated clip: "+r["id"])
            seen.add(r["pcm_sha256"])
            if split=="validation":
                val_chapters.add(unit)
                protected_text.add(text_key(r["text"]))
            elif unit in val_chapters:
                raise ValueError("Validation chapter in training")
    if not splits["train"] or not splits["validation"]:
        raise ValueError("Empty split")
    summary=dict(dataset=SOURCE,url=URL,config="Tamil",shards=len(files),source_rates=dict(Counter(r["source_rate"] for r in rows)),
                 all=stats(rows),**{s:stats(rr) for s,rr in splits.items()},
                 excluded_genesis_chapters=sorted(chapters),validation_chapters=sorted(val_chapters),
                 review_reasons=dict(Counter(r["reason"] for r in splits["review"])),verified=True)
    write(out/"summary.json",json.dumps(summary,ensure_ascii=False,indent=2))
    print(json.dumps({s:summary[s] for s in ("all","train","validation","review","held_out","review_reasons")}),flush=True)
    write(out/"README.md",f"""# Open Bible Tamil for ASR

[Open Bible, Tamil]({URL}) provides Parquet audio and transcripts. Text uses NFC normalization and consistent whitespace. Automated checks verified audio and text pairing. Individual verses may still need a listening review.

Use the directory containing the JSONL manifests as the dataset path. WAV files contain mono 16 kHz, 16-bit PCM. TSV files list IDs and transcripts.

| Manifest | Clips | Hours | Use |
| --- | ---: | ---: | --- |
| train.jsonl | {summary['train']['clips']} | {summary['train']['hours']:.2f} | Training |
| validation.jsonl | {summary['validation']['clips']} | {summary['validation']['hours']:.2f} | Validation on separate chapters |
| held_out.jsonl | {summary['held_out']['clips']} | {summary['held_out']['hours']:.2f} | Reserved Genesis test chapters |
| review.jsonl | {summary['review']['clips']} | {summary['review']['hours']:.2f} | Deferred for review (see reason) |

Validation holds out about two percent of eligible chapters. Speakers may appear in both splits. Read only train.jsonl for training because the audio directory includes deferred verses. Check how digits are spoken. Clips longer than 25 seconds remain untrimmed. See summary.json for details.

The shard and zero-based row_index identify the original record. The pcm_sha256 hash covers raw audio samples. Sermon data is kept separate.
""")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=5)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-only",action="store_true")
    mode.add_argument("--follow-shards",action="store_true",
                      help="Verify parts from a running WAV-only conversion and assemble manifests")
    mode.add_argument("--wav-only",action="store_true")
    args = parser.parse_args()
    out = args.root / "training_data" / VERSION
    files, meta = inventory(args.root,out)
    if args.follow_shards:
        verify(args.root,out,files,args.workers,meta)
        return
    if not args.verify_only:
        with ThreadPoolExecutor(args.workers) as pool:
            list(pool.map(shard_job,[(i,f,out) for i,f in enumerate(files)]))
        if args.wav_only:
            return
        materialize(args.root,out,meta)
    verify(args.root,out,files,args.workers)


if __name__ == "__main__":
    main()
