"""Compare the original and fine-tuned NeMo checkpoints on the locked benchmark."""
import argparse
import hashlib
import json
import wave
from pathlib import Path

from benchmark_asr import loaded_selection, read_jsonl, wav_file, write_json
from finetuning.common import PUBLIC_DATA, ROOT, read_audio
from finetuning.rescore_tamil_word_boundaries import METRICS, SCORING_NOTE, score
from finetuning.train_indicconformer import CHECKPOINT_NAME


def transcribe(clips, root, checkpoint):
    import torch
    from nemo.collections.asr.models import ASRModel
    from tqdm import tqdm

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ASRModel.restore_from(str(checkpoint), map_location=torch.device("cpu")).to(device).eval()
    tokenizer = model.tokenizer.tokenizers_dict["ta"]
    blank = len(tokenizer.vocab)
    predictions = []
    with torch.inference_mode():
        for clip in tqdm(clips, desc=checkpoint.name, unit="clip"):
            audio = torch.from_numpy(read_audio(wav_file(root, clip))).unsqueeze(0).to(device)
            lengths = torch.tensor([audio.shape[-1]], device=device)
            encoded, lengths = model(input_signal=audio, input_signal_length=lengths)
            log_probs = model.ctc_decoder(encoder_output=encoded, language_ids=["ta"])
            frames = log_probs[0, :int(lengths[0])].argmax(-1).tolist()
            ids = [token for i, token in enumerate(frames) if token != blank and (i == 0 or token != frames[i - 1])]
            predictions.append({"id": clip["id"], "text": tokenizer.ids_to_text(ids)})
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--dataset", type=Path, default=PUBLIC_DATA)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    clips = loaded_selection(args.root, args.benchmark)
    used_audio = {row["pcm_sha256"] for split in ("train", "validation")
                  for row in read_jsonl(args.dataset / f"{split}.jsonl")}
    for clip in clips:
        with wave.open(str(wav_file(args.root, clip))) as handle:
            pcm = handle.readframes(handle.getnframes())
        if hashlib.sha256(pcm).hexdigest() in used_audio:
            raise ValueError(f"Benchmark audio also appears in training or validation: {clip['id']}")

    args.output.mkdir(parents=True, exist_ok=False)
    checkpoints = {"original_nemo": args.root / "models" / CHECKPOINT_NAME, "finetuned_nemo": args.checkpoint}
    prior = json.loads((args.benchmark / "scores.json").read_text(encoding="utf-8"))
    scores = {"datasets": prior["datasets"], "models": prior["models"], "checkpoints": {}}
    labels = {"original_nemo": "IndicConformer Original (NeMo)", "finetuned_nemo": "IndicConformer Fine-Tune (NeMo)"}
    for key, checkpoint in checkpoints.items():
        predictions = transcribe(clips, args.root, checkpoint)
        (args.output / f"{key}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in predictions), encoding="utf-8"
        )
        by_id = {row["id"]: row["text"] for row in predictions}
        datasets = {}
        for part in ("clean_audio", "predigt_audio"):
            selected = [clip for clip in clips if clip["dataset"] == part]
            datasets[part] = score(selected, by_id)
        scores["models"][key] = {"name": labels[key], "settings": "NeMo FP32, Tamil CTC greedy", "datasets": datasets}
        scores["checkpoints"][key] = str(checkpoint)
    scores["selection_sha256"] = hashlib.sha256((args.benchmark / "selection.json").read_bytes()).hexdigest()
    write_json(args.output / "scores.json", scores)

    lines = ["# IndicConformer on the Tamil ASR benchmark", "",
             "Local evaluation used NeMo FP32 and greedy Tamil CTC decoding for both checkpoints.",
             "All scores use the original benchmark WAV files and reference transcripts.",
             "No test clip matched a training or validation PCM hash.", "",
             SCORING_NOTE, "",
             "| Model | Clean WER | Clean boundary-tolerant WER | Clean CER | Sermon WER | Sermon boundary-tolerant WER | Sermon CER |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in scores["models"].values():
        cells = [f"{row['datasets'][part][metric]:.2f} %" if metric in row['datasets'][part] else "–"
                 for part in ("clean_audio", "predigt_audio") for metric in METRICS]
        lines.append("| " + " | ".join([row["name"], *cells]) + " |")
    (args.output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
