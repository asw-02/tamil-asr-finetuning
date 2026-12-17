"""Merge a trained Whisper LoRA adapter and export an INT8 faster-whisper model."""
import argparse
import gc
import shutil
import tempfile
from pathlib import Path

import torch
from ctranslate2.converters import TransformersConverter
from peft import PeftModel
from transformers import WhisperForConditionalGeneration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--adapter", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Output already exists: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="whisper-export-", dir=args.output.parent) as tmp:
        temp = Path(tmp)
        print("Loading base model and merging adapter on CPU", flush=True)
        model = WhisperForConditionalGeneration.from_pretrained(
            str(args.base), local_files_only=True, torch_dtype=torch.float16, low_cpu_mem_usage=True
        )
        merged = PeftModel.from_pretrained(model, str(args.adapter), local_files_only=True).merge_and_unload(safe_merge=True)
        merged_dir = temp / "merged"
        merged.save_pretrained(merged_dir, safe_serialization=True)
        del merged, model
        gc.collect()
        for name in ("tokenizer.json", "tokenizer_config.json", "preprocessor_config.json", "special_tokens_map.json"):
            shutil.copyfile(args.base / name, merged_dir / name)
        print("Converting merged model to CTranslate2 INT8", flush=True)
        converted = temp / "converted"
        TransformersConverter(str(merged_dir), copy_files=["tokenizer.json", "preprocessor_config.json"]).convert(
            str(converted), quantization="int8"
        )
        converted.rename(args.output)
    print(f"Saved: {args.output}", flush=True)


if __name__ == "__main__":
    main()
