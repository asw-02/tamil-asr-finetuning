"""Shared evaluation helpers for Tamil ASR fine-tuning."""
import hashlib
import json
import os
import unicodedata
from pathlib import Path


NAMES = {
    "whisper-base": "Whisper Base",
    "whisper-small": "Whisper Small",
    "whisper-large-v3": "Whisper Large v3",
    "indicconformer": "AI4Bharat IndicConformer Tamil 120M (CTC)",
    "elevenlabs": "ElevenLabs Scribe v3",
}


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def write_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def wav_file(root, clip):
    return root / "test_data" / clip["dataset"] / clip["audio_path"]


def loaded_selection(root, run):
    clips = json.loads((run / "selection.json").read_text(encoding="utf-8"))["clips"]
    for clip in clips:
        if hashlib.sha256(wav_file(root, clip).read_bytes()).hexdigest() != clip["sha256"]:
            raise ValueError(f"Source changed: {clip['id']}")
    return clips


def whisper(model_path):
    import torch
    from faster_whisper import WhisperModel

    # Keep PyTorch's bundled CUDA runtime and cuDNN visible on Windows.
    dll_directory = os.add_dll_directory(str(Path(torch.__file__).parent / "lib")) if os.name == "nt" else None
    model = WhisperModel(str(model_path), device="cuda", compute_type="float16", local_files_only=True)

    def transcribe(path):
        _ = dll_directory
        segments, _ = model.transcribe(str(path), language="ta", task="transcribe", beam_size=5,
                                       temperature=0, condition_on_previous_text=False, vad_filter=False)
        return " ".join(segment.text.strip() for segment in segments).strip()

    return transcribe


def normalize(text):
    text = unicodedata.normalize("NFC", text.casefold())
    characters = []
    for char in text:
        category = unicodedata.category(char)
        if category == "Cf":
            continue
        if category == "Nd":
            char = str(unicodedata.decimal(char))
        characters.append(" " if category[0] in "PS" else char)
    return " ".join("".join(characters).split())


def distance(first, second):
    row = list(range(len(second) + 1))
    for i, left in enumerate(first, 1):
        previous = row
        row = [i]
        for j, right in enumerate(second, 1):
            row.append(min(row[-1] + 1, previous[j] + 1, previous[j-1] + (left != right)))
    return row[-1]


def word_boundary_distance(reference, hypothesis):
    """Word edit distance with free matches of identically spelled word groups."""
    def offsets(words):
        positions = [0]
        for word in words:
            positions.append(positions[-1] + len(word))
        return positions

    ref_offsets, hyp_offsets = offsets(reference), offsets(hypothesis)
    ref_text, hyp_text = "".join(reference), "".join(hypothesis)
    if ref_text == hyp_text:
        return 0
    n, m = len(reference), len(hypothesis)
    costs = [[n + m] * (m + 1) for _ in range(n + 1)]
    costs[0][0] = 0
    for i in range(n + 1):
        for j in range(m + 1):
            cost = costs[i][j]
            if i < n:
                costs[i + 1][j] = min(costs[i + 1][j], cost + 1)
            if j < m:
                costs[i][j + 1] = min(costs[i][j + 1], cost + 1)
            if i == n or j == m:
                continue
            ref_word, hyp_word = reference[i], hypothesis[j]
            costs[i + 1][j + 1] = min(costs[i + 1][j + 1], cost + (ref_word != hyp_word))
            if ref_word == hyp_word or not (ref_word.startswith(hyp_word) or hyp_word.startswith(ref_word)):
                continue

            # Find the first shared word boundary in the concatenated strings.
            # A longer exact match can continue from that boundary at the same cost.
            end_ref, end_hyp = i + 1, j + 1
            while end_ref <= n and end_hyp <= m:
                ref_length = ref_offsets[end_ref] - ref_offsets[i]
                hyp_length = hyp_offsets[end_hyp] - hyp_offsets[j]
                if ref_length == hyp_length:
                    if ref_text[ref_offsets[i]:ref_offsets[end_ref]] == hyp_text[hyp_offsets[j]:hyp_offsets[end_hyp]]:
                        costs[end_ref][end_hyp] = min(costs[end_ref][end_hyp], cost)
                    break
                if ref_length < hyp_length:
                    end_ref += 1
                else:
                    end_hyp += 1
    return costs[n][m]
