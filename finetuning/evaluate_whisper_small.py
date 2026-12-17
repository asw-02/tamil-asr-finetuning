"""Evaluate a Whisper checkpoint and its LoRA adapter on the fixed Tamil benchmark."""
import argparse
import hashlib
import json
import os
import shutil
import tempfile
import wave
from pathlib import Path

from benchmark_asr import loaded_selection, read_jsonl, wav_file, whisper, write_json
from finetuning.common import PUBLIC_DATA, ROOT
from finetuning.rescore_tamil_word_boundaries import DATASETS, SCORING_NOTE, score


def converted_models(base, adapter, directory):
    import torch
    from ctranslate2.converters import TransformersConverter
    from peft import PeftModel
    from transformers import WhisperForConditionalGeneration

    original = directory / "original"
    TransformersConverter(str(base), copy_files=["tokenizer.json", "preprocessor_config.json"]).convert(
        str(original), quantization="float16"
    )
    model = WhisperForConditionalGeneration.from_pretrained(str(base), local_files_only=True, dtype=torch.float32)
    merged = PeftModel.from_pretrained(model, str(adapter), local_files_only=True).merge_and_unload(safe_merge=True)
    merged_path = directory / "merged"
    merged.save_pretrained(merged_path)
    del merged, model
    for name in ("tokenizer.json", "tokenizer_config.json", "preprocessor_config.json", "special_tokens_map.json"):
        shutil.copyfile(base / name, merged_path / name)
    trained = directory / "finetuned"
    TransformersConverter(str(merged_path), copy_files=["tokenizer.json", "preprocessor_config.json"]).convert(
        str(trained), quantization="float16"
    )
    return {"original": original, "finetuned": trained}


def main():
    from tqdm import tqdm

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("small", "large-v3"), default="small")
    parser.add_argument("--dataset", type=Path, default=PUBLIC_DATA)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.environ.setdefault("USE_TF", "0")
    model_name = {"small": "Whisper Small", "large-v3": "Whisper Large v3"}[args.model]
    clips = loaded_selection(ROOT, args.benchmark)
    fingerprints = {row["pcm_sha256"] for split in ("train", "validation")
                    for row in read_jsonl(args.dataset / f"{split}.jsonl")}
    for clip in clips:
        with wave.open(str(wav_file(ROOT, clip))) as wav:
            if hashlib.sha256(wav.readframes(wav.getnframes())).hexdigest() in fingerprints:
                raise ValueError(f"Training or validation audio in benchmark: {clip['id']}")
    if args.output.exists():
        raise FileExistsError(args.output)

    base = ROOT / "models" / f"openai-whisper-{args.model}-train"
    with tempfile.TemporaryDirectory(prefix=f"whisper-{args.model}-") as temporary:
        models = converted_models(base, args.adapter, Path(temporary))
        args.output.mkdir(parents=True)
        scores = {}
        for key, folder in models.items():
            transcribe = whisper(folder)
            predictions = {clip["id"]: transcribe(wav_file(ROOT, clip)) for clip in tqdm(clips, desc=key, unit="Clip")}
            del transcribe
            with (args.output / f"{key}.jsonl").open("x", encoding="utf-8") as handle:
                for clip_id, text in predictions.items():
                    handle.write(json.dumps({"id": clip_id, "text": text}, ensure_ascii=False) + "\n")
            scores[key] = {}
            for part in DATASETS:
                selected = [clip for clip in clips if clip["dataset"] == part]
                scores[key][part] = {**score(selected, predictions), "clips": len(selected)}

    write_json(args.output / "scores.json", {
        "selection_sha256": hashlib.sha256((args.benchmark / "selection.json").read_bytes()).hexdigest(),
        "models": scores,
        "checkpoint": str(base),
        "adapter": str(args.adapter),
        "dataset": str(args.dataset),
    })
    lines = [f"# {model_name} on the Tamil test set", "",
             "Both models use the same local Whisper checkpoint. The fine-tuned version includes merged LoRA weights.",
             "Both runs used faster-whisper in CUDA FP16 with Tamil and beam size 5 on 32 Bible reading clips and 45 sermon clips.",
             "No test clip matched a training or validation PCM hash.",
             SCORING_NOTE, "",
             "| Model | Clean boundary-tolerant WER | Clean CER | Sermon boundary-tolerant WER | Sermon CER |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for key, name in (("original", f"{model_name} Original"), ("finetuned", f"{model_name} LoRA")):
        values = [f"{scores[key][part][metric]:.2f} %" for part in DATASETS
                  for metric in ("wer_ignore_word_boundaries", "cer")]
        lines.append("| " + " | ".join([name, *values]) + " |")
    report = "\n".join(lines) + "\n"
    (args.output / "report.md").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
