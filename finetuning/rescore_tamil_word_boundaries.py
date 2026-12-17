"""Rescore the locked Tamil benchmark without penalizing word boundaries."""
import argparse
from pathlib import Path

from benchmark_asr import NAMES, loaded_selection, normalize, read_jsonl, word_boundary_distance
from finetuning.common import ROOT, error_counts, error_rates


DATASETS = ("clean_audio", "predigt_audio")
METRICS = ("wer", "wer_ignore_word_boundaries", "cer")
SCORING_NOTE = (
    "Boundary-tolerant WER treats word groups with identical characters after space removal as equivalent. "
    "The denominator is the normalized reference word count. CER excludes spaces."
)


def score(selected, predictions):
    counts = []
    boundary_errors = 0
    for clip in selected:
        reference = normalize(clip["reference_text"])
        hypothesis = normalize(predictions[clip["id"]])
        counts.append(error_counts(reference, hypothesis))
        boundary_errors += word_boundary_distance(reference.split(), hypothesis.split())
    totals = [sum(items) for items in zip(*counts, strict=True)]
    return {**error_rates(totals), "wer_ignore_word_boundaries": error_rates((boundary_errors, totals[1], 0, 0))["wer"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--nemo-results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    clips = loaded_selection(args.root, args.benchmark)
    clip_ids = {clip["id"] for clip in clips}
    subsets = {part: [clip for clip in clips if clip["dataset"] == part] for part in DATASETS}
    models = [(name, args.benchmark / f"{key}.jsonl") for key, name in NAMES.items()]
    models.extend([
        ("IndicConformer Original (NeMo)", args.nemo_results / "original_nemo.jsonl"),
        ("IndicConformer Fine-Tune (NeMo)", args.nemo_results / "finetuned_nemo.jsonl"),
    ])
    lines = ["# Tamil ASR benchmark with boundary-tolerant scoring", "",
             f"Test set with {len(subsets['clean_audio'])} Bible reading clips and {len(subsets['predigt_audio'])} sermon clips.",
             SCORING_NOTE, "",
             "| Model | Clean WER | Clean boundary-tolerant WER | Clean CER | Sermon WER | Sermon boundary-tolerant WER | Sermon CER |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, path in models:
        rows = read_jsonl(path)
        predictions = {row["id"]: row["text"] for row in rows}
        if len(predictions) != len(rows) or predictions.keys() != clip_ids:
            raise ValueError(f"Missing, unexpected or duplicate predictions in {path}")
        cells = [name]
        for selected in subsets.values():
            result = score(selected, predictions)
            cells.extend(f"{result[metric]:.2f} %" for metric in METRICS)
        lines.append("| " + " | ".join(cells) + " |")
    report = "\n".join(lines) + "\n"
    with args.output.open("x", encoding="utf-8") as handle:
        handle.write(report)
    print(report, end="")


if __name__ == "__main__":
    main()
