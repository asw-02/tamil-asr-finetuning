"""Create paired 5–8 s and 10–20 s datasets from identical accepted sermon audio."""
import argparse
import hashlib
import json
import math
import shutil
import sys
import wave
from collections import Counter, defaultdict
from pathlib import Path

from benchmark_asr import loaded_selection, read_jsonl, wav_file, write_json
from finetuning.common import RATE, ROOT, load_data
from finetuning.prepare_sermon_training import align_words, cut_points, segments_from


def short_pieces(words, spans, start, end):
    boundaries = [start] + [(a[1] + b[0]) // 2 for a, b in zip(spans, spans[1:])] + [end]
    if boundaries != sorted(boundaries):
        raise ValueError("Unordered word boundaries")
    best = {0: (0.0, [])}
    for stop in range(1, len(boundaries)):
        options = []
        for begin, (cost, path) in best.items():
            duration = boundaries[stop] - boundaries[begin]
            if not 5000 <= duration <= 8000:
                continue
            if stop < len(words) and spans[stop - 1][1] > spans[stop][0]:
                continue
            pause = min(400, max(0, spans[stop][0] - spans[stop - 1][1])) if stop < len(words) else 0
            score = cost + ((duration - 6500) / 1000) ** 2 - pause / 1000
            options.append((score, path + [(begin, stop)]))
        if options:
            best[stop] = min(options, key=lambda item: item[0])
    if len(words) not in best:
        raise ValueError("No complete partition into 5–8 second clips")
    return [(boundaries[a], boundaries[b], " ".join(words[a:b])) for a, b in best[len(words)][1]]


def save_wav(path, pcm):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setparams((1, 2, RATE, len(pcm) // 2, "NONE", "not compressed"))
        handle.writeframes(pcm)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "training_data" / "predigt_tamil_v2-speaker-split")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path(".models/sermon-preparation-v2"))
    parser.add_argument("--transcripts", type=Path, default=ROOT / "training_data" / "predigt_tamil_v2" / "transcripts")
    parser.add_argument("--alignment-runtime", type=Path, default=Path(".models/genesis-alignment"))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    runtime = args.alignment_runtime.resolve()
    sys.path[:0] = [str(runtime), str(runtime / "python")]
    import torch
    from finetuning.alignment import romanize
    from torchaudio.pipelines import MMS_FA
    from uroman import Uroman

    torch.set_num_threads(4)
    romanizer = Uroman()
    train, validation = load_data(args.dataset)
    candidates = [row for row in train if 10 <= row["duration"] <= 20]
    by_source = defaultdict(list)
    for row in candidates:
        by_source[row["source_audio"]].append(row)
    benchmark = loaded_selection(ROOT, ROOT / "benchmark" / "2026-11-13-01")
    test_hashes = set()
    for clip in benchmark:
        with wave.open(str(wav_file(ROOT, clip)), "rb") as handle:
            test_hashes.add(hashlib.sha256(handle.readframes(handle.getnframes())).hexdigest())
    protected = test_hashes | {row["pcm_sha256"] for row in validation}
    args.output.mkdir(parents=True)
    datasets = {"short_5_8": [], "long_10_20": []}
    exclusions, parent_ids = [], []
    for source, rows in by_source.items():
        source_path = Path(source)
        with source_path.open("rb") as handle:
            source_hash = hashlib.file_digest(handle, "sha256").hexdigest()
        cache = torch.load(args.cache / f"{source_path.stem}.pt", weights_only=True, map_location="cpu")
        if source_hash != cache["source_sha256"]:
            raise ValueError(f"Stale alignment for {source}")
        transcript = args.transcripts / Path(rows[0]["source_transcript"]).name
        sections = {(s.start, s.end): s for s in segments_from(transcript)}
        by_section = defaultdict(list)
        for row in rows:
            by_section[row["source_start_s"], row["source_end_s"]].append(row)
        for key, parents in by_section.items():
            section = sections[key]
            try:
                words, spans, _ = align_words(section, cache["probs"], torch, MMS_FA, romanize, romanizer)
                original_pieces = cut_points(words, spans, section.start * 1000, section.end * 1000)
                span_map, offset = {}, 0
                for begin, stop, text in original_pieces:
                    count = len(text.split())
                    span_map[begin, stop] = (text, spans[offset:offset + count])
                    offset += count
            except (ValueError, RuntimeError) as error:
                exclusions.extend({"id": row["id"], "reason": str(error)} for row in parents)
                continue
            for parent in parents:
                start, end = parent["start_ms"], parent["end_ms"]
                label, word_spans = span_map[start, end]
                if label != parent["text"]:
                    raise ValueError(f"Reference changed for {parent['id']}")
                try:
                    pieces = short_pieces(label.split(), word_spans, start, end)
                except ValueError as error:
                    exclusions.append({"id": parent["id"], "reason": str(error)})
                    continue
                with wave.open(parent["audio_filepath"], "rb") as handle:
                    if (handle.getnchannels(), handle.getsampwidth(), handle.getframerate()) != (1, 2, RATE):
                        raise ValueError(f"Unexpected audio format for {parent['id']}")
                    pcm = handle.readframes(handle.getnframes())
                fingerprint = hashlib.sha256(pcm).hexdigest()
                if fingerprint != parent["pcm_sha256"] or fingerprint in protected:
                    raise ValueError(f"Invalid or held-out parent audio {parent['id']}")
                parent_ids.append(parent["id"])
                short_audio, short_text = [], []
                for variant, clips in (("long_10_20", [(start, end, label)]), ("short_5_8", pieces)):
                    for i, (begin, stop, text) in enumerate(clips):
                        ident = f"{parent['id']}_{variant}_{i + 1:02d}"
                        relative = f"audio/{ident}.wav"
                        data = pcm[(begin - start) * (RATE // 1000) * 2:(stop - start) * (RATE // 1000) * 2]
                        sha = hashlib.sha256(data).hexdigest()
                        if sha in protected:
                            raise ValueError(f"Held-out audio in {ident}")
                        save_wav(args.output / variant / relative, data)
                        row = {**parent, "id": ident, "audio_filepath": relative, "text": text,
                               "duration": (stop - begin) / 1000, "start_ms": begin, "end_ms": stop,
                               "pcm_sha256": sha, "training_group": parent["id"], "parent_pcm_sha256": fingerprint}
                        datasets[variant].append(row)
                        if variant == "short_5_8":
                            short_audio.append(data)
                            short_text.append(text)
                assert b"".join(short_audio) == pcm and " ".join(short_text) == label
        print(source_path.name, "processed", len(rows), "candidate parents", flush=True)
    if len(parent_ids) < 100:
        raise ValueError("Insufficient matched training material")
    summaries = {}
    for variant, rows in datasets.items():
        folder = args.output / variant
        for row in validation:
            destination = folder / "validation_audio" / Path(row["audio_filepath"]).name
            destination.parent.mkdir(exist_ok=True)
            shutil.copyfile(row["audio_filepath"], destination)
        validation_rows = [{**row, "audio_filepath": f"validation_audio/{Path(row['audio_filepath']).name}"}
                           for row in validation]
        for split, entries in (("train", rows), ("validation", validation_rows)):
            (folder / f"{split}.jsonl").write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in entries), encoding="utf-8")
        load_data(folder)
        limits = (5, 8) if variant == "short_5_8" else (10, 20)
        assert all(limits[0] <= r["duration"] <= limits[1] for r in rows)
        assert {r["training_group"] for r in rows} == set(parent_ids)
        assert len({r["pcm_sha256"] for r in rows}) == len(rows)
        summaries[variant] = {"clips": len(rows), "groups": len(parent_ids),
                              "milliseconds": sum(r["end_ms"] - r["start_ms"] for r in rows),
                              "speakers": dict(Counter(r["speaker"] for r in rows)),
                              "validation_clips": len(validation_rows)}
    assert summaries["short_5_8"]["milliseconds"] == summaries["long_10_20"]["milliseconds"]
    write_json(args.output / "summary.json", {"datasets": summaries, "excluded_parents": exclusions,
               "matching": "Short clips concatenate exactly to their long parent waveform and reference text.",
               "optimizer_groups_per_epoch": len(parent_ids), "updates_per_epoch": math.ceil(len(parent_ids) / 8)})
    print(json.dumps(summaries), flush=True)


if __name__ == "__main__":
    main()
