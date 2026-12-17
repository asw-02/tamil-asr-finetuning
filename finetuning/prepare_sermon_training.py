"""Prepare Tamil training WAVs from timestamped sermon transcripts."""
import argparse
import hashlib
import json
import re
import subprocess
import sys
import unicodedata
import wave
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from benchmark_asr import read_jsonl, write_json
from finetuning.common import RATE, ROOT, load_split


CLOCK_STAMP = r"\d+:[0-5]\d(?::[0-5]\d)?"
TIMESTAMPS = re.compile(
    rf"\[(?P<clock_start>{CLOCK_STAMP})\s*[–—-]\s*(?P<clock_end>{CLOCK_STAMP})\]"
    r"|^[ \t]*(?P<sec_start>\d+)\s*[–—-]\s*(?P<sec_end>\d+)\s*s:",
    re.MULTILINE,
)
NUMBERS = {
    1: "ஒன்று", 5: "ஐந்து", 6: "ஆறு", 8: "எட்டு", 11: "பதினொன்று", 12: "பன்னிரண்டு",
    13: "பதின்மூன்று", 14: "பதினான்கு", 15: "பதினைந்து", 16: "பதினாறு", 17: "பதினேழு",
    18: "பதினெட்டு", 19: "பத்தொன்பது", 20: "இருபது", 21: "இருபத்தொன்று",
    22: "இருபத்திரண்டு", 23: "இருபத்து மூன்று", 24: "இருபத்து நான்கு",
    25: "இருபத்தைந்து", 26: "இருபத்தாறு", 27: "இருபத்தேழு", 28: "இருபத்தெட்டு",
    30: "முப்பது", 31: "முப்பத்தொன்று", 33: "முப்பத்து மூன்று", 36: "முப்பத்தாறு",
    37: "முப்பத்தேழு", 40: "நாற்பது", 46: "நாற்பத்தாறு", 72: "எழுபத்திரண்டு",
    80: "எண்பது", 120: "நூற்றி இருபது", 151: "நூற்று ஐம்பத்தொன்று",
    215: "இருநூற்றுப் பதினைந்து", 300: "முந்நூறு", 500: "ஐந்நூறு",
    2000: "இரண்டாயிரம்", 2022: "இரண்டாயிரத்து இருபத்திரண்டு",
    2: "இரண்டு", 3: "மூன்று", 4: "நான்கு", 7: "ஏழு", 9: "ஒன்பது", 10: "பத்து",
    29: "இருபத்தொன்பது", 32: "முப்பத்திரண்டு", 34: "முப்பத்து நான்கு",
    39: "முப்பத்தொன்பது", 42: "நாற்பத்திரண்டு", 45: "நாற்பத்தைந்து",
    51: "ஐம்பத்தொன்று", 52: "ஐம்பத்திரண்டு", 100: "நூறு", 116: "நூற்றுப் பதினாறு",
    217: "இருநூற்றுப் பதினேழு", 685: "அறுநூற்று எண்பத்தைந்து",
    969: "தொள்ளாயிரத்து அறுபத்தொன்பது", 2023: "இரண்டாயிரத்து இருபத்து மூன்று",
    38: "முப்பத்தெட்டு", 50: "ஐம்பது", 97: "தொண்ணூற்றேழு", 731: "எழுநூற்று முப்பத்தொன்று",
}
NUMBER_ENDINGS = {
    "ஆம்": "ாம்", "ஆவது": "ாவது", "வது": "ாவது", "ஐ": "ை", "ஐயும்": "ையும்",
    "ஐப்": "ைப்", "ல்": "ில்", "லிருந்து": "ிலிருந்து", "லும்": "ிலும்", "ன்": "ின்",
}
NUMBER_SUFFIXES = "|".join(sorted((*NUMBER_ENDINGS, "க்கு", "ல"), key=len, reverse=True))
NUMBER_PATTERN = re.compile(rf"(?P<digits>\d+)(?:[-–]?(?P<suffix>{NUMBER_SUFFIXES})(?![\u0B80-\u0BFF]))?")


@dataclass(frozen=True)
class Segment:
    start: int
    end: int
    text: str


def replace_numbers(text):
    def spelled_out(match):
        number = NUMBERS[int(match["digits"])]
        suffix = match["suffix"] or ""
        if suffix in NUMBER_ENDINGS:
            if not number.endswith("ு"):
                raise ValueError(f"Cannot inflect {match[0]}")
            return number[:-1] + NUMBER_ENDINGS[suffix]
        return number + suffix

    return NUMBER_PATTERN.sub(spelled_out, text)


def timestamp_seconds(stamp):
    seconds = 0
    for part in stamp.split(":"):
        seconds = seconds * 60 + int(part)
    return seconds


def read_timestamped_segments(path):
    """Read timestamp ranges with the original text for review."""
    text = path.read_text(encoding="utf-8-sig")
    marks = list(TIMESTAMPS.finditer(text))
    if not marks:
        raise ValueError(f"No timestamps in {path}")
    segments = []
    for index, match in enumerate(marks):
        end_of_text = marks[index + 1].start() if index + 1 < len(marks) else len(text)
        start = timestamp_seconds(match["clock_start"] or match["sec_start"])
        end = timestamp_seconds(match["clock_end"] or match["sec_end"])
        if start >= end or (segments and start < segments[-1].end):
            raise ValueError(f"Invalid segment in {path.name} at {start}–{end} s")
        segments.append(Segment(start, end, text[match.end():end_of_text].strip()))
    return segments


def segments_from(path):
    segments = []
    for segment in read_timestamped_segments(path):
        label = replace_numbers(unicodedata.normalize("NFC", " ".join(segment.text.split())))
        if re.search(r"\d", label) or not re.search(r"[\u0B80-\u0BFF]", label):
            raise ValueError(f"Invalid segment in {path.name} at {segment.start}–{segment.end} s")
        segments.append(Segment(segment.start, segment.end, label))
    return segments


def cut_points(words, spans, start, end):
    """Keep section boundaries and place additional cuts between aligned words."""
    if end - start <= 25000:
        return [(start, end, " ".join(words))]
    boundaries = [start] + [(a[1] + b[0]) // 2 for a, b in zip(spans, spans[1:])] + [end]
    if boundaries != sorted(boundaries):
        raise ValueError("No ordered word boundaries")
    clips = []
    first = 0
    while first < len(words):
        candidates = [i for i in range(first + 1, len(words) + 1)
                      if 500 <= boundaries[i] - boundaries[first] <= 25000
                      and (i == len(words) or end - boundaries[i] >= 500)]
        if not candidates:
            raise ValueError("No split within the supported duration")
        if candidates[-1] == len(words):
            last = candidates[-1]
        else:
            last = min(candidates, key=lambda i: abs(boundaries[i] - boundaries[first] - 14000)
                       - (2500 if words[i - 1].endswith((".", "?", "!", ";")) else 0)
                       - min(max(0, spans[i][0] - spans[i - 1][1]), 1000))
        clips.append((boundaries[first], boundaries[last], " ".join(words[first:last])))
        first = last
    return clips


def align_words(segment, probs, torch, bundle, romanize, romanizer):
    from torchaudio.functional import forced_align, merge_tokens

    words = segment.text.split()
    roman_words = [romanize(romanizer, word) for word in words]
    if not any(roman_words):
        raise ValueError("Missing romanization")
    dictionary = bundle.get_dict()
    star = dictionary["*"]
    targets = [star] + [dictionary[c] for word in roman_words for c in word] + [star]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # The cached MMS model emits one frame every 20 ms.
    frames = probs[segment.start * 50:segment.end * 50]
    path, scores = forced_align(frames[None].to(device),
                                torch.tensor([targets], dtype=torch.int32, device=device), blank=0)
    spans = merge_tokens(path[0].cpu(), scores[0].cpu().exp())
    if [span.token for span in spans] != targets:
        raise ValueError("Incomplete CTC word alignment")
    bounds, confidences = [], []
    index = 1
    for roman_word in roman_words:
        if not roman_word:
            boundary = bounds[-1][1] if bounds else segment.start * 1000
            bounds.append((boundary, boundary))
            confidences.append(confidences[-1] if confidences else 1.0)
            continue
        tokens = spans[index:index + len(roman_word)]
        bounds.append((segment.start * 1000 + tokens[0].start * 20, segment.start * 1000 + tokens[-1].end * 20))
        confidences.append(sum(token.score for token in tokens) / len(tokens))
        index += len(roman_word)
    return words, bounds, confidences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    raw_data = ROOT / "data" / "raw_data"
    legacy_raw_data = ROOT / "training_data" / "raw_data"
    if not raw_data.is_dir() and legacy_raw_data.is_dir():
        raw_data = legacy_raw_data
    parser.add_argument("--raw", type=Path, default=raw_data)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--alignment-runtime", type=Path, required=True)
    parser.add_argument("--recording", action="append", default=[], metavar="FILENAME",
                        help="Prepare a specific MP3 and its transcript_<stem>.txt. Repeat for more recordings.")
    parser.add_argument("--recordings-manifest", type=Path, help="Local JSON list of speaker, filename and reserve_seconds.")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    entries = json.loads(args.recordings_manifest.read_text(encoding="utf-8")) if args.recordings_manifest else []
    configured = {}
    for entry in entries:
        name, speaker, reserve = entry["filename"], entry["speaker"], entry["reserve_seconds"]
        path = Path(name)
        if path.name != name or path.suffix.lower() != ".mp3" or not isinstance(reserve, int) or reserve < 0:
            parser.error(f"Invalid recording configuration: {name}")
        key = path.stem.casefold()
        if key in configured:
            parser.error(f"Duplicate recording configuration: {name}")
        configured[key] = (speaker, name, reserve, speaker)
    recordings = []
    for name in args.recording:
        path = Path(name)
        if path.name != name or path.suffix.lower() != ".mp3":
            parser.error(f"Expected a raw MP3 filename: {name}")
        default = (path.stem.rsplit("_", 1)[-1], name, 0, path.stem)
        speaker, _, reserve, _ = configured.get(path.stem.casefold(), default)
        recordings.append((speaker, name, reserve, path.stem))
    if not recordings:
        recordings = list(configured.values())
    if not recordings:
        parser.error("Provide --recording or --recordings-manifest")
    if len({recording[3].casefold() for recording in recordings}) != len(recordings):
        parser.error("Each recording can only be supplied once")

    sys.path[:0] = [str(args.alignment_runtime.resolve()), str((args.alignment_runtime / "python").resolve())]
    import torch
    from finetuning.alignment import romanize
    from rapidfuzz.distance import Levenshtein
    from torchaudio.pipelines import MMS_FA
    from uroman import Uroman

    torch.set_num_threads(4)
    romanizer = Uroman()
    benchmark = read_jsonl(ROOT / "test_data" / "predigt_audio" / "manifest.jsonl")
    held_out = set()
    for row in benchmark:
        with wave.open(str(ROOT / "test_data" / "predigt_audio" / row["audio_path"]), "rb") as audio:
            held_out.add(hashlib.sha256(audio.readframes(audio.getnframes())).hexdigest())
    args.output.mkdir(parents=True)
    for folder in ("audio", "transcripts", "review_audio"):
        (args.output / folder).mkdir()
    training, review, summary = [], [], {}
    seen = set()
    for speaker, filename, reserve, transcript_key in recordings:
        source = args.raw / filename
        candidates = [args.raw / f"{prefix}_{key}.txt"
                      for key in (transcript_key, source.stem)
                      for prefix in ("transcript", "transkript")]
        transcript = next((p for p in candidates if p.is_file()), candidates[0])
        recording_id = re.sub(r"[^a-z0-9]+", "_", transcript_key.lower())
        segments = segments_from(transcript)
        (args.output / "transcripts" / transcript.name).write_text(
            "\n\n".join(f"{s.start} – {s.end} s: {s.text}" for s in segments) + "\n", encoding="utf-8")
        audio = subprocess.check_output(["ffmpeg", "-v", "error", "-nostdin", "-i", str(source),
                                         "-map", "0:a:0", "-ac", "1", "-ar", str(RATE), "-f", "s16le", "pipe:1"])
        cache = torch.load(args.cache / f"{transcript_key}.pt", weights_only=True, map_location="cpu")
        source_sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
        if cache["source_sha256"] != source_sha256:
            raise ValueError(f"Stale alignment for {source.name}")
        predicted = json.loads((args.cache / f"{transcript_key}.json").read_text(encoding="utf-8"))
        if isinstance(predicted, dict):
            if predicted["source_sha256"] != source_sha256:
                raise ValueError(f"Stale acoustic check for {source.name}")
            predicted = predicted["tokens"]
        counters = Counter()
        for segment in segments:
            if segment.start < reserve:
                counters["held_out_seconds"] += segment.end - segment.start
                continue
            start, end = segment.start * 1000, segment.end * 1000
            if end * (RATE // 1000) * 2 > len(audio):
                raise ValueError(f"Timestamp outside {source.name}: {segment.end}")
            try:
                words, spans, confidence = align_words(segment, cache["probs"], torch, MMS_FA, romanize, romanizer)
                pieces = cut_points(words, spans, start, end)
                exception = None
            except (ValueError, RuntimeError) as error:
                pieces = [(start, end, segment.text)]
                words, confidence = segment.text.split(), [0.0] * len(segment.text.split())
                exception = str(error)
            offset = 0
            for begin, stop, label in pieces:
                length = len(label.split())
                local_scores = confidence[offset:offset + length]
                offset += length
                observed = "".join(char for ms, char in predicted if begin <= ms < stop).strip()
                expected = romanize(romanizer, label)
                observed_roman = romanize(romanizer, observed)
                error = Levenshtein.distance(expected, observed_roman) / max(1, len(expected))
                quality = sum(local_scores) / len(local_scores)
                pcm = audio[begin * (RATE // 1000) * 2:stop * (RATE // 1000) * 2]
                fingerprint = hashlib.sha256(pcm).hexdigest()
                reasons = []
                if exception:
                    reasons.append("alignment_failed")
                if not .5 <= (stop - begin) / 1000 <= 25:
                    reasons.append("duration")
                if fingerprint in held_out or fingerprint in seen:
                    reasons.append("duplicate_audio")
                if not observed_roman or (error > .42 and quality < .60) or error > .75 or quality < .35:
                    reasons.append("uncertain_audio_text_match")
                ident = f"sermon_{recording_id}_{begin:07d}_{stop:07d}"
                relpath = f"{'review_audio' if reasons else 'audio'}/{ident}.wav"
                with wave.open(str(args.output / relpath), "wb") as wav:
                    wav.setparams((1, 2, RATE, len(pcm) // 2, "NONE", "not compressed"))
                    wav.writeframes(pcm)
                row = {"id": ident, "audio_filepath": relpath, "duration": (stop - begin) / 1000,
                       "text": label, "lang": "ta", "speaker": speaker, "source": "sermon",
                       "source_audio": str(source), "source_transcript": str(transcript),
                       "start_ms": begin, "end_ms": stop, "source_start_s": segment.start,
                       "source_end_s": segment.end, "pcm_sha256": fingerprint,
                       "alignment_confidence": round(quality, 4), "independent_roman_error": round(error, 4)}
                if reasons:
                    review.append({**row, "reasons": reasons, "independent_text": observed, "alignment_error": exception})
                    counters["review_clips"] += 1
                    counters["review_ms"] += stop - begin
                else:
                    training.append(row)
                    seen.add(fingerprint)
                    counters["training_clips"] += 1
                    counters["training_ms"] += stop - begin
        summary[transcript_key] = dict(counters)
        print(transcript_key, json.dumps(summary[transcript_key]), flush=True)
    for name, rows in (("train", training), ("review", review)):
        (args.output / f"{name}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    validated = load_split(args.output, "train")
    for row in validated:
        if re.search(r"\d", row["text"]):
            raise ValueError(f"Unexpanded number in {row['id']}")
        with wave.open(row["audio_filepath"], "rb") as wav:
            if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, RATE):
                raise ValueError(f"Unexpected audio format in {row['id']}")
            if wav.getnframes() != (row["end_ms"] - row["start_ms"]) * (RATE // 1000):
                raise ValueError(f"Incorrect duration for {row['id']}")
            if hashlib.sha256(wav.readframes(wav.getnframes())).hexdigest() != row["pcm_sha256"]:
                raise ValueError(f"Incorrect audio hash for {row['id']}")
    result = {
        "training_clips": len(training), "training_seconds": sum(r["duration"] for r in training),
        "review_clips": len(review), "review_seconds": sum(r["duration"] for r in review),
        "recordings": summary,
    }
    reserved = {key: reserve for _, _, reserve, key in recordings if reserve}
    if reserved:
        result["reserved_initial_seconds"] = reserved
    write_json(args.output / "summary.json", result)


if __name__ == "__main__":
    main()
