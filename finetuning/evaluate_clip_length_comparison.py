"""Evaluate paired short/long IndicConformer training runs on the fixed benchmark."""
import argparse
import hashlib
import json
import math
import wave
from pathlib import Path

from benchmark_asr import loaded_selection, read_jsonl, wav_file, write_json
from finetuning.common import ROOT, load_data
from finetuning.evaluate_indicconformer import transcribe
from finetuning.rescore_tamil_word_boundaries import DATASETS, METRICS, SCORING_NOTE, score


def publish(path, text):
    pending = path.with_name(path.name + ".tmp")
    pending.write_text(text, encoding="utf-8")
    pending.replace(path)
    assert path.read_text(encoding="utf-8") == text


def measure(rows, subsets):
    predictions = {row["id"]: row["text"] for row in rows}
    ids = {clip["id"] for clips in subsets.values() for clip in clips}
    if len(predictions) != len(rows) or predictions.keys() != ids:
        raise ValueError("Missing or duplicate test predictions")
    return {part: score(selected, predictions) for part, selected in subsets.items()}


def table_row(name, result):
    cells = [f"{result[part][metric]:.2f} %" for part in DATASETS for metric in METRICS]
    return "| " + " | ".join([name, *cells]) + " |"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, default=ROOT / "benchmark" / "2026-11-13-01")
    args = parser.parse_args()
    summary = json.loads((args.dataset / "summary.json").read_text(encoding="utf-8"))
    selection_sha = hashlib.sha256((args.benchmark / "selection.json").read_bytes()).hexdigest()
    clips = loaded_selection(ROOT, args.benchmark)
    subsets = {part: [c for c in clips if c["dataset"] == part] for part in DATASETS}
    assert [len(rows) for rows in subsets.values()] == [32, 45]
    test_hashes = set()
    for part, selected in subsets.items():
        refs = {r["id"]: r["reference_text"] for r in read_jsonl(ROOT / "test_data" / part / "manifest.jsonl")}
        for clip in selected:
            assert clip["reference_text"] == refs[clip["id"]]
            with wave.open(str(wav_file(ROOT, clip)), "rb") as handle:
                test_hashes.add(hashlib.sha256(handle.readframes(handle.getnframes())).hexdigest())
    models, validation_history = {}, {}
    baseline_path = None
    labels = {"short_5_8": "IndicConformer · training clips 5–8 s",
              "long_10_20": "IndicConformer · training clips 10–20 s"}
    common_checkpoint_sha = None
    for variant, name in labels.items():
        run = args.run / variant
        state = json.loads((run / "queue.json").read_text(encoding="utf-8-sig"))
        job = state["jobs"][0]
        assert job["status"] == "complete" and job["exit_code"] == 0 and job["epochs"] == 3
        assert state["group_training_clips"] and Path(state["dataset"]).resolve() == (args.dataset / variant).resolve()
        base = Path(state["base_checkpoint"])
        with base.open("rb") as handle:
            sha = hashlib.file_digest(handle, "sha256").hexdigest()
        if common_checkpoint_sha is None:
            common_checkpoint_sha, baseline_path = sha, base.parent.parent / "benchmark" / "finetuned_nemo.jsonl"
        assert sha == common_checkpoint_sha
        train, validation = load_data(args.dataset / variant)
        assert len(train) == summary["datasets"][variant]["clips"] and len(validation) == 126
        assert not (test_hashes & {r["pcm_sha256"] for r in train + validation})
        progress = json.loads((run / "indicconformer" / "progress.json").read_text(encoding="utf-8"))
        updates = math.ceil(summary["datasets"][variant]["groups"] / 8) * 3
        assert progress["phase"] == "complete" and progress["updates"] == updates and progress["epochs"] == 3
        history = read_jsonl(run / "indicconformer" / "validation.jsonl")
        assert [row["epoch"] for row in history] == [1, 2, 3]
        validation_history[variant] = history
        best = min(history, key=lambda row: row["wer"])
        destination = run / "benchmark"
        destination.mkdir(exist_ok=True)
        path = destination / "finetuned_nemo.jsonl"
        checkpoint = run / "indicconformer" / "best.nemo"
        if not path.is_file():
            print(f"Testing {variant}, selected additional epoch {best['epoch']}", flush=True)
            predictions = transcribe(clips, ROOT, checkpoint)
            measure(predictions, subsets)
            publish(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in predictions))
        values = measure(read_jsonl(path), subsets)
        models[variant] = {"name": name, "selected_epoch": best["epoch"], "datasets": values,
                           "checkpoint": str(checkpoint), "optimizer_steps": updates}
        write_json(destination / "scores.json", {"selection_sha256": selection_sha, **models[variant]})
        print(table_row(name, values), flush=True)
    baseline = measure(read_jsonl(baseline_path), subsets)
    seconds = summary["datasets"]["short_5_8"]["milliseconds"] / 1000
    assert summary["datasets"]["short_5_8"]["milliseconds"] == summary["datasets"]["long_10_20"]["milliseconds"]
    lines = [
        "# IndicConformer training with 5–8 vs. 10–20 second clips", "",
        f"Both datasets contain {seconds:.3f} seconds of audio from "
        f"{summary['datasets']['short_5_8']['groups']} source segments. The short clips split at "
        "automatically aligned word boundaries. Concatenating each group reproduces the audio "
        "and reference text of the corresponding long clip.", "",
        "Both runs started from sermon epoch 8 with a fresh AdamW optimizer, a learning rate of 3e-5, "
        "SpecAugment and three additional epochs. Each batch contains all clips from two source segments. "
        "Gradients accumulate over four batches. CTC loss is normalized by total token length per source "
        "segment. Both runs use the same segment order.", "",
        "| Clip length | Additional epoch | Validation WER | Validation CER |",
        "| --- | ---: | ---: | ---: |",
    ]
    for variant, history in validation_history.items():
        for row in history:
            lines.append(f"| {variant} | {row['epoch']} | {row['wer']:.2f} % | {row['cer']:.2f} % |")
    lines.extend([
        "", "Checkpoints were selected by WER on the same 126 validation clips. "
        "Both evaluations use the same 32 clean and 45 sermon clips with NeMo FP32 "
        "and greedy Tamil CTC decoding.", "", SCORING_NOTE, "",
        "| Model | Clean WER | Clean boundary-tolerant WER | Clean CER | Sermon WER | Sermon boundary-tolerant WER | Sermon CER |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        table_row("IndicConformer · Baseline epoch 8", baseline),
        *(table_row(item["name"], item["datasets"]) for item in models.values()), "",
        "This comparison covers three more epochs on a shared subset of previously seen sermon recordings "
        "with one random seed. The benchmark folders contain the test transcripts.", "",
        "[Short clips](short_5_8/benchmark/finetuned_nemo.jsonl) · "
        "[Long clips](long_10_20/benchmark/finetuned_nemo.jsonl) · [Metrics](scores.json)",
    ])
    write_json(args.run / "scores.json", {"selection_sha256": selection_sha, "data": summary,
               "baseline": baseline, "models": models, "validation": validation_history})
    publish(args.run / "report.md", "\n".join(lines) + "\n")
    main = args.benchmark / "report.md"
    original = main.read_text(encoding="utf-8")
    link = f"[Training clip length comparison](../../finetuning_runs/{args.run.name}/report.md)"
    added = [table_row(item["name"], item["datasets"]) for item in models.values()]
    if link not in original:
        # Match the table itself so older reports work regardless of language.
        rows = original.splitlines()
        matches = [i for i, row in enumerate(rows)
                   if row.startswith("|") and "Clean WER" in row and row.count("|") == 8]
        if len(matches) != 1:
            raise ValueError("Expected one seven-column WER table in the benchmark report")
        end = matches[0] + 1
        while end < len(rows) and rows[end].startswith("|"):
            end += 1
        updated = "\n".join(rows[:end] + added + rows[end:])
        updated = updated.rstrip() + "\n\n" + link + "\n"
        assert main.read_text(encoding="utf-8") == original
        publish(main, updated)
    else:
        assert all(row in original for row in added)
    print("\n".join(line for line in lines if line.startswith("|")), flush=True)


if __name__ == "__main__":
    main()
