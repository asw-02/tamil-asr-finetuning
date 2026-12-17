"""Turn the cached Genesis alignments into a training split outside the Clean test chapters."""
import argparse
import json
import shutil
import sys
import wave
from collections import Counter
from pathlib import Path

from benchmark_asr import read_jsonl, write_json
from finetuning.common import PUBLIC_DATA, ROOT, ensure_empty_folder, load_data
from finetuning.prepare_public import RATE, benchmark_keys, pcm_hash, text_key


def split_cuts(source, alignment):
    # Partition the silence between verses without moving any cut into aligned speech.
    samples_per_ms = RATE // 1000
    end_of_audio = len(source) // samples_per_ms
    for index, row in enumerate(alignment):
        begin, end = row["speech_start_ms"], row["speech_end_ms"]
        previous_end = alignment[index - 1]["speech_end_ms"] if index else 0
        next_begin = alignment[index + 1]["speech_start_ms"] if index + 1 < len(alignment) else end_of_audio
        start = max(0, begin - 220, (previous_end + begin) // 2)
        stop = min(end_of_audio, end + 360, (end + next_begin) // 2)
        yield start, stop


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--alignment", type=Path, default=Path(__file__).resolve().parents[1] / ".models" / "genesis-alignment")
    args = parser.parse_args()
    ensure_empty_folder(args.output)

    sys.path[:0] = [str(args.alignment.resolve()), str((args.alignment / "python").resolve())]
    from finetuning.alignment import RAW, decode, distance, read_verses, romanize, write_jsonl
    from uroman import Uroman

    clean = ROOT / "test_data" / "clean_audio"
    clean_rows = read_jsonl(clean / "manifest.jsonl") + read_jsonl(clean / "review.jsonl")
    protected = {row["chapter"] for row in clean_rows}
    chapters = sorted(set(range(1, 51)) - protected)
    for chapter in chapters:
        for filename in (f"alignment_{chapter:02d}.json", f"vakyansh_{chapter:02d}.json"):
            if not (args.alignment / filename).is_file():
                raise FileNotFoundError(args.alignment / filename)

    reserved_hashes, reserved_texts = benchmark_keys(ROOT)
    reserved_texts.update(text_key(row["reference_text"]) for row in clean_rows)
    validation_source = read_jsonl(PUBLIC_DATA / "validation.jsonl")
    reserved_hashes.update(row["pcm_sha256"] for row in validation_source)
    reserved_texts.update(text_key(row["text"]) for row in validation_source)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "audio").mkdir()

    romanizer = Uroman()
    seen = set()
    training, review = [], []
    source_total = 0
    for chapter in chapters:
        source = decode(chapter, RAW)
        alignment, transcript = [json.loads((args.alignment / f"{name}_{chapter:02d}.json").read_text(encoding="utf-8"))
                                 for name in ("alignment", "vakyansh")]
        verses = read_verses(chapter, RAW)
        if [(row["id"], row["reference_text"]) for row in alignment] != [(v.id, v.text) for v in verses]:
            raise ValueError(f"Alignment reference mismatch in chapter {chapter}")
        source_total += len(verses)
        before = len(training)
        for row, (start, stop) in zip(alignment, split_cuts(source, alignment), strict=True):
            reference = row["reference_text"]
            expected = row["roman_reference"]
            observed = "".join(char for ms, char in transcript if start <= ms < stop).strip()
            independent_error = distance(expected, romanize(romanizer, observed)) / len(expected)
            duration = (stop - start) / 1000
            pcm = source[start * (RATE // 1000):stop * (RATE // 1000)].tobytes()
            fingerprint = pcm_hash(pcm)
            item = {"id": row["id"], "text": reference, "chapter": chapter, "verse": row["verse"],
                    "source_audio": row["source_audio"], "start_ms": start, "end_ms": stop,
                    "duration": duration, "lang": "ta", "source": "genesis", "pcm_sha256": fingerprint,
                    "mms_score": row["confidence"], "mms_error": row["greedy_error"],
                    "independent_error": round(independent_error, 4)}
            if not 0 <= start <= row["speech_start_ms"] < row["speech_end_ms"] <= stop or not .5 <= duration <= 25:
                review.append({**item, "reason": "invalid_verse_bounds"})
            elif fingerprint in reserved_hashes or text_key(reference) in reserved_texts:
                review.append({**item, "reason": "matches_held_out_audio_or_text"})
            elif fingerprint in seen:
                review.append({**item, "reason": "duplicate_pcm"})
            elif independent_error > .26 or (independent_error > .16 and (row["confidence"] < .9 or row["greedy_error"] > .14)):
                review.append({**item, "reason": "uncertain_alignment", "independent_text": observed})
            else:
                path = f"audio/{row['id']}.wav"
                with wave.open(str(args.output / path), "wb") as wav:
                    wav.setparams((1, 2, RATE, len(pcm) // 2, "NONE", "not compressed"))
                    wav.writeframes(pcm)
                training.append({**item, "audio_filepath": path})
                seen.add(fingerprint)
        print(f"Chapter {chapter}: {len(training) - before}/{len(verses)} verses", flush=True)

    # Retain the external FLEURS split so all eligible Genesis chapters can contribute to training.
    validation = []
    (args.output / "validation_audio").mkdir()
    for row in validation_source:
        path = f"validation_audio/{row['id']}.wav"
        shutil.copyfile(PUBLIC_DATA / row["audio_filepath"], args.output / path)
        validation.append({**row, "audio_filepath": path})

    write_jsonl(args.output / "train.jsonl", training)
    write_jsonl(args.output / "validation.jsonl", validation)
    write_jsonl(args.output / "review.jsonl", review)
    train_rows, val_rows = load_data(args.output)
    if {row["chapter"] for row in train_rows} != set(chapters) or len(train_rows) + len(review) != source_total:
        raise ValueError("Genesis coverage mismatch")
    for row in train_rows + val_rows:
        with wave.open(row["audio_filepath"], "rb") as wav:
            if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (RATE, 1, 2):
                raise ValueError(f"Unexpected WAV format: {row['id']}")
            if pcm_hash(wav.readframes(wav.getnframes())) != row["pcm_sha256"]:
                raise ValueError(f"PCM hash mismatch: {row['id']}")
    summary = {"excluded_clean_chapters": sorted(protected), "training_chapters": chapters, "source_verses": source_total,
               "training_clips": len(train_rows), "training_seconds": round(sum(row["duration"] for row in train_rows), 3),
               "validation_clips": len(val_rows), "validation_source": "FLEURS ta_in dev",
               "review_counts": dict(Counter(row["reason"] for row in review))}
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
