"""Render the model queue and trainer progress as a self-refreshing local page."""
import argparse
import json
import time
from datetime import datetime
from html import escape
from pathlib import Path


MODELS = {
    "indicconformer": "IndicConformer Tamil 120M",
    "whisper-small": "Whisper Small",
    "whisper-large-v3": "Whisper Large v3",
}
TERMINAL = {"complete", "failed"}


def read_object(path):
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}


def validation_results(folder, model):
    if model == "indicconformer":
        path = folder / "validation.jsonl"
        results = []
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    results.append(json.loads(line))
                except ValueError:
                    continue
        return results
    results = {}
    for path in folder.glob("checkpoint-*/trainer_state.json"):
        for row in read_object(path).get("log_history", []):
            if "eval_wer" in row:
                results[row["epoch"]] = {"epoch": row["epoch"], "wer": row["eval_wer"], "cer": row["eval_cer"]}
    return list(results.values())


def number(value, decimals=0):
    return f"{value:,.{decimals}f}"


def duration(seconds):
    seconds = max(0, int(seconds))
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes:02d} min" if hours else f"{minutes} min {seconds:02d} s"


def progress_bar(label, current, total):
    return (
        f'<div class="bar"><span>{label}</span><strong>{number(current)} / {number(total)}</strong></div>'
        f'<progress aria-label="{label}" value="{current}" max="{total}"></progress>'
    )


def model_card(root, job):
    model, status, epochs = job["model"], job["status"], job["epochs"]
    epoch_offset = job.get("epoch_offset", 0)
    total_epochs = epochs + epoch_offset
    folder = root / model
    progress = read_object(folder / "progress.json")
    phase = progress.get("phase", "")
    description = {
        "queued": "Waiting for GPU", "starting": "Starting", "running": "Loading model and data",
        "complete": "Complete", "failed": "Failed",
    }[status]
    eta = ""
    bars = ""
    if status == "complete":
        bars = progress_bar("Epochs", total_epochs, total_epochs)
    if status == "running" and progress:
        epoch = progress.get("epoch", 0)
        epoch = min(epochs, max(1, int(epoch + 0.9999))) + epoch_offset
        if model == "indicconformer":
            description = "Validation" if phase == "validation" else "Training"
            if phase == "train" and progress.get("batches"):
                bars = progress_bar("Batches this epoch", progress["batch"], progress["batches"])
                if "epoch_eta_seconds" in progress:
                    eta = "This epoch · " + duration(progress["epoch_eta_seconds"])
        else:
            remaining = progress.get("eta_seconds")
            description = phase
            if phase == "Saving checkpoint" and remaining is not None:
                description = "Training"
            if progress.get("steps"):
                bars = progress_bar("Total training steps", progress["step"], progress["steps"])
            if phase == "Validation" and progress.get("validation_clips"):
                bars += progress_bar("Validated clips", progress["validated"], progress["validation_clips"])
            if remaining is not None:
                label = "Validation" if phase == "Validation" else "Training steps"
                eta = label + " · " + duration(remaining)
        if phase not in ("Loading model", ""):
            description += f" · Epoch {epoch} of {total_epochs}"

    results = validation_results(folder, model)
    if "wer" in progress and not any(abs(row["wer"] - progress["wer"]) < 1e-9 for row in results):
        results.append({"wer": progress["wer"], "cer": progress["cer"]})
    scores = ""
    if results:
        best = min(results, key=lambda row: row["wer"])
        best_epoch = f' · Epoch {number(best["epoch"] + epoch_offset)}' if "epoch" in best else ""
        scores = (
            f'<div class="metrics"><p>Best validation result{best_epoch}</p>'
            f'<div><small>WER</small><strong>{number(best["wer"], 2)} %</strong></div>'
            f'<div><small>CER</small><strong>{number(best["cer"], 2)} %</strong></div></div>'
        )
    logfile = root / f"{model}.err.log"
    output = folder / ("best.nemo" if model == "indicconformer" else "best_adapter")
    links = []
    if logfile.is_file():
        links.append(f'<a href="{model}.err.log">Training log</a>')
    if output.exists():
        links.append(f'<a href="{output.relative_to(root).as_posix()}">Best checkpoint</a>')
    info = f'<p class="eta">Estimated time remaining · {eta}</p>' if eta else ""
    foot = f'<footer>{"".join(links)}</footer>' if links else ""
    return (
        f'<article class="{status}"><h2>{MODELS[model]}</h2>'
        f'<p class="phase">{escape(description)}</p>{bars}{info}{scores}{foot}</article>'
    )


def render(root, queue):
    jobs = queue["jobs"]
    terminal = all(job["status"] in TERMINAL for job in jobs)
    completed = sum(job["status"] == "complete" for job in jobs)
    dataset = read_object(Path(queue["dataset"]) / "summary.json")
    counts = ""
    if "train" in dataset and "validation" in dataset:
        counts = f' · {dataset["train"]["clips"]} training clips · {dataset["validation"]["clips"]} validation clips'
    updated = datetime.now().strftime("%H:%M:%S")
    refresh = '' if terminal else '<meta http-equiv="refresh" content="5">'
    cards = "".join(model_card(root, job) for job in jobs)
    return f'''<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
{refresh}<title>Training progress · Tamil ASR</title>
<style>
:root {{ color-scheme: dark; font: 16px/1.5 Inter, "Segoe UI", sans-serif; background: #101419; color: #f1f5fa; }}
body {{ margin: 0; }} main {{ max-width: 1180px; margin: 0 auto; padding: 56px 26px; }}
header {{ display: flex; flex-wrap: wrap; gap: 12px 28px; justify-content: space-between; align-items: end; margin-bottom: 28px; }}
h1 {{ margin: 0; font-size: clamp(1.85rem, 4vw, 2.75rem); letter-spacing: -.035em; }}
header p {{ margin: 4px 0 0; color: #adc0d1; }} small {{ color: #adc0d1; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 290px), 1fr)); gap: 16px; }}
article {{ --accent: #a5b2bf; display: flex; flex-direction: column; padding: 23px; border: 1px solid #34414d;
           border-radius: 16px; background: #1a222b; min-width: 0; }}
article.running, article.starting {{ --accent: #80d9fc; border-color: #517b8b; }}
article.complete {{ --accent: #8fdfb5; }} article.failed {{ --accent: #ffa997; }}
h2 {{ font-size: 1.16rem; letter-spacing: -.014em; margin: 0; }}
.phase {{ color: var(--accent); font-weight: 600; margin: 7px 0 19px; }}
.bar {{ display: flex; justify-content: space-between; gap: 9px; font-size: .85rem; color: #c4cfda; }}
progress {{ width: 100%; height: 10px; margin: 7px 0 15px; appearance: none; background: #2e3945; border: 0; border-radius: 12px; }}
progress::-webkit-progress-bar {{ background: #2e3945; border-radius: 12px; }}
progress::-webkit-progress-value {{ background: var(--accent); border-radius: 12px; }}
progress::-moz-progress-bar {{ background: var(--accent); border-radius: 12px; }}
.eta {{ margin: 0 0 13px; color: #b5c5d4; font-size: .85rem; }}
.metrics {{ display: grid; grid-template-columns: 1fr 1fr; gap: 2px 8px; padding-top: 12px; border-top: 1px solid #34414d; }}
.metrics p {{ grid-column: 1/-1; color: #c4cfda; margin: 0 0 7px; font-size: .85rem; }}
.metrics strong {{ display: block; font-size: 1.45rem; font-variant-numeric: tabular-nums; }}
footer {{ display: flex; flex-wrap: wrap; gap: 8px 18px; margin-top: auto; padding-top: 18px; font-size: .88rem; }}
a {{ color: #95d8f4; text-underline-offset: 3px; }}
</style></head>
<body><main>
<header><div><h1>Training progress</h1><p>{completed} of {len(jobs)} models complete{counts}</p></div>
<small>Updated {updated}{'' if terminal else ' · Refreshes every 5 seconds'}</small></header>
<div class="grid">{cards}</div>
</main></body></html>
''', terminal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("--watch", action="store_true", help="Refresh while the queue is active")
    args = parser.parse_args()
    root = args.run_directory.resolve(strict=True)
    page, staging = root / "training-progress.html", root / ".training-progress.html.tmp"
    while True:
        queue = read_object(root / "queue.json")
        if queue:
            html, terminal = render(root, queue)
            staging.write_text(html, encoding="utf-8")
            try:
                staging.replace(page)
            except PermissionError:
                if not args.watch or not page.is_file():
                    raise
            else:
                if not args.watch or terminal:
                    break
        elif not args.watch or not page.is_file():
            raise ValueError(f"Cannot read queue.json in {root}")
        time.sleep(4)


if __name__ == "__main__":
    main()
