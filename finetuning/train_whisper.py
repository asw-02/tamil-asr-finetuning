"""Prepare or train a LoRA adapter for Whisper Small or Large v3."""
import argparse
import json
import os
import time
from pathlib import Path

from finetuning.common import (
    PUBLIC_DATA, RATE, ROOT, ensure_empty_folder, error_counts, error_rates, load_data, read_audio,
)


class SpeechDataset:
    def __init__(self, examples, processor, max_tokens):
        self.processor = processor
        self.examples = []
        for row in examples:
            labels = processor.tokenizer(row["text"]).input_ids
            if len(labels) <= max_tokens:
                self.examples.append((row, labels))
        if not self.examples:
            raise ValueError("All transcript sequences exceeded the model's token limit")
        print(f"Usable clips: {len(self.examples)}/{len(examples)} (target limit: {max_tokens} tokens)")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        row, labels = self.examples[index]
        samples = read_audio(row["audio_filepath"])
        features = self.processor.feature_extractor(samples, sampling_rate=RATE).input_features[0]
        return {"input_features": features, "labels": labels}


def batch_for_model(examples, processor, decoder_start):
    features = processor.feature_extractor.pad(
        [{"input_features": item["input_features"]} for item in examples], return_tensors="pt"
    )
    targets = processor.tokenizer.pad([{"input_ids": item["labels"]} for item in examples], return_tensors="pt")
    labels = targets["input_ids"].masked_fill(targets["attention_mask"].ne(1), -100)
    if (labels[:, 0] == decoder_start).all():
        labels = labels[:, 1:]
    features["labels"] = labels
    return features


def metric_function(tokenizer, prediction):
    predictions = tokenizer.batch_decode(prediction.predictions, skip_special_tokens=True)
    labels = prediction.label_ids.copy()
    labels[labels == -100] = tokenizer.pad_token_id
    references = tokenizer.batch_decode(labels, skip_special_tokens=True)
    return error_rates(tuple(map(sum, zip(*(error_counts(ref, hyp) for ref, hyp in zip(references, predictions, strict=True))))))


def progress_callback(output, validation_clips):
    from tqdm.auto import tqdm
    from transformers import TrainerCallback

    class Progress(TrainerCallback):
        def __init__(self):
            self.started = time.monotonic()
            self.train_bar = None
            self.eval_bar = None
            self.status = {"phase": "Loading model", "step": 0, "steps": 0, "epoch": 0,
                           "epochs": 0, "validation_clips": validation_clips, "validated": 0}
            self.publish()

        def publish(self):
            values = self.status
            values["elapsed_seconds"] = round(time.monotonic() - self.started)
            step, steps = values["step"], values["steps"]
            validated, total = values["validated"], values["validation_clips"]
            eta = values.get("eta_seconds")
            remaining = f"{eta // 60} min {eta % 60:02d} s" if eta is not None else "–"
            loss = f"{values['loss']:.3f}" if "loss" in values else "–"
            scores = f"{values['wer']:.2f} % WER · {values['cer']:.2f} % CER" if "wer" in values else "–"
            refresh = '<meta http-equiv="refresh" content="5">' if values["phase"] not in ("Complete", "Failed") else ""
            html = f'''<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
{refresh}<title>Whisper training</title>
<style>
body {{font: 17px system-ui; background: #eef2f6; color: #142438; margin: 0;}}
main {{max-width: 640px; margin: 8vh auto; background: white; padding: 32px; border-radius: 16px;}}
h1 {{margin-top: 0;}} progress {{width: 100%; height: 22px; accent-color: #126b60;}}
dl {{display: grid; grid-template-columns: 1fr 1fr; gap: 12px;}} dd {{margin: 0; font-weight: 600;}}
@media (max-width: 720px) {{main {{margin: 0; border-radius: 0;}}}}
</style>
<main><h1>Whisper LoRA</h1><p><strong>{values['phase']}</strong></p>
<label for="train">Training · {step:,} / {steps:,} steps</label>
<progress id="train" value="{step}" max="{max(1, steps)}"></progress>
<label for="validation">Validation · {validated} / {total} Clips</label>
<progress id="validation" value="{validated}" max="{total}"></progress>
<dl><dt>Epochs</dt><dd>{values['epoch']:.2f} / {values['epochs']:g}</dd>
<dt>Time remaining in this phase</dt><dd>{remaining}</dd>
<dt>Training Loss</dt><dd>{loss}</dd><dt>Validation</dt><dd>{scores}</dd></dl>
<small>Last updated at {time.strftime('%H:%M:%S')}</small></main></html>
'''
            for name, content in (("progress.html", html), ("progress.json", json.dumps(values) + "\n")):
                path = output / name
                staging = path.with_suffix(path.suffix + ".tmp")
                staging.write_text(content, encoding="utf-8")
                for attempt in range(3):
                    try:
                        staging.replace(path)
                        break
                    except PermissionError:
                        if attempt == 2:
                            print(f"Update for {name} skipped because the file is open", flush=True)
                        else:
                            time.sleep(0.05)

        def on_train_begin(self, args, state, control, **kwargs):
            self.train_started = time.monotonic()
            self.status.update(phase="Training", steps=state.max_steps, epochs=state.num_train_epochs)
            self.train_bar = tqdm(total=state.max_steps, desc="Training", unit="step", mininterval=2)
            self.publish()

        def on_step_end(self, args, state, control, **kwargs):
            step = state.global_step
            self.train_bar.update(step - self.train_bar.n)
            if step == 1 or step % 5 == 0 or step == state.max_steps:
                elapsed = time.monotonic() - self.train_started
                self.status.update(phase="Training", step=step, epoch=state.epoch or 0,
                                   eta_seconds=round(elapsed / step * (state.max_steps - step)))
                self.publish()

        def on_prediction_step(self, args, state, control, **kwargs):
            if self.eval_bar is None:
                self.eval_started = time.monotonic()
                self.eval_bar = tqdm(total=validation_clips, desc="Validation", unit="Clip", mininterval=2)
                self.status.update(phase="Validation", validated=0, eta_seconds=None)
            self.eval_bar.update()
            seen = self.eval_bar.n
            if seen == 1 or seen % 5 == 0 or seen == validation_clips:
                elapsed = time.monotonic() - self.eval_started
                self.status.update(validated=seen, eta_seconds=round(elapsed / seen * (validation_clips - seen)))
                self.publish()

        def on_evaluate(self, args, state, control, metrics, **kwargs):
            if self.eval_bar is not None:
                self.eval_bar.close()
                self.eval_bar = None
            self.status.update(phase="Saving checkpoint", validated=validation_clips, eta_seconds=None,
                               wer=metrics["eval_wer"], cer=metrics["eval_cer"])
            self.publish()

        def on_log(self, args, state, control, logs, **kwargs):
            if self.train_bar is not None and "loss" in logs:
                self.status["loss"] = logs["loss"]
                self.train_bar.set_postfix(loss=f"{logs['loss']:.3f}")

        def finish(self, phase):
            for bar in (self.train_bar, self.eval_bar):
                if bar is not None:
                    bar.close()
            self.status.update(phase=phase, eta_seconds=None)
            self.publish()

    return Progress()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("small", "large-v3"), required=True)
    parser.add_argument("--dataset", type=Path, default=PUBLIC_DATA)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--train", action="store_true", help="Explicitly start training. Otherwise run data preflight.")
    args = parser.parse_args()

    os.environ.setdefault("USE_TF", "0")
    import torch
    from transformers import WhisperConfig, WhisperProcessor

    checkpoint = args.checkpoint or ROOT / "models" / f"openai-whisper-{args.model}-train"
    processor = WhisperProcessor.from_pretrained(str(checkpoint), language="tamil", task="transcribe", local_files_only=True)
    model_config = WhisperConfig.from_pretrained(str(checkpoint), local_files_only=True)
    if not (checkpoint / "model.safetensors").is_file():
        parser.error(f"Training weights missing: {checkpoint / 'model.safetensors'}")
    train_rows, validation_rows = load_data(args.dataset)
    training = SpeechDataset(train_rows, processor, model_config.max_target_positions)
    validation = SpeechDataset(validation_rows, processor, model_config.max_target_positions)
    first_batch = batch_for_model([training[0], validation[0]], processor, model_config.decoder_start_token_id)
    print("Features:", tuple(first_batch["input_features"].shape), "labels:", tuple(first_batch["labels"].shape))
    print("CUDA available:", torch.cuda.is_available())
    if not args.train:
        print("Preflight complete. No training started.")
        return

    if args.output is None or args.epochs < 1 or not torch.cuda.is_available():
        parser.error("Training requires --output, at least one epoch and a CUDA-enabled PyTorch installation")
    ensure_empty_folder(args.output)
    args.output.mkdir(parents=True, exist_ok=True)
    from functools import partial
    from peft import LoraConfig, get_peft_model
    from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments, WhisperForConditionalGeneration

    class WhisperTrainer(Seq2SeqTrainer):
        def prediction_step(self, *args, **kwargs):
            # Generation calls the encoder directly, outside the autocast used by model.forward.
            with self.accelerator.autocast():
                return super().prediction_step(*args, **kwargs)

    bfloat16 = torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bfloat16 and args.model == "large-v3" else torch.float32
    model = WhisperForConditionalGeneration.from_pretrained(str(checkpoint), dtype=dtype, local_files_only=True)
    model.config.use_cache = False
    model.generation_config.language = "tamil"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    model.generation_config.num_beams = 5
    model.generation_config.max_length = model_config.max_target_positions
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=["q_proj", "v_proj"]))
    model.print_trainable_parameters()

    batch = 2 if args.model == "small" else 1
    training_args = Seq2SeqTrainingArguments(
        output_dir=str(args.output), num_train_epochs=args.epochs,
        per_device_train_batch_size=batch, per_device_eval_batch_size=1,
        gradient_accumulation_steps=8 // batch,
        learning_rate=1e-4, warmup_ratio=0.05,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=bfloat16, fp16=not bfloat16, eval_strategy="epoch", save_strategy="epoch",
        load_best_model_at_end=True, metric_for_best_model="wer", greater_is_better=False,
        predict_with_generate=True, save_total_limit=2, logging_steps=25, eval_accumulation_steps=8,
        remove_unused_columns=False, label_names=["labels"], dataloader_num_workers=0,
        report_to="none", seed=20261113, disable_tqdm=True,
    )
    progress = progress_callback(args.output, len(validation))
    trainer = WhisperTrainer(
        model=model, args=training_args, train_dataset=training, eval_dataset=validation,
        data_collator=partial(batch_for_model, processor=processor, decoder_start=model_config.decoder_start_token_id),
        processing_class=processor, compute_metrics=partial(metric_function, processor.tokenizer),
        callbacks=[progress],
    )
    try:
        trainer.train()
        trainer.save_model(str(args.output / "best_adapter"))
        processor.save_pretrained(str(args.output / "best_adapter"))
    except BaseException:
        progress.finish("Failed")
        raise
    progress.finish("Complete")


if __name__ == "__main__":
    main()
