"""Fine-tune the original AI4Bharat hybrid model using its Tamil CTC head."""
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from finetuning.common import (
    PUBLIC_DATA, RATE, ROOT, ensure_empty_folder, error_counts, error_rates, load_data, read_audio,
)

CHECKPOINT_NAME = "indicconformer_stt_ta_hybrid_rnnt_large.nemo"
TRAIN_SEED = 20261113
NOISE_PROBABILITY = 0.35
NOISE_SNR_DB = (18.0, 25.0)


def add_background_noise(signal, background, rng):
    start = rng.integers(len(background) - len(signal) + 1)
    noise = background[start:start + len(signal)]
    noise = noise - noise.mean()
    noise_rms = np.sqrt(np.mean(noise ** 2))
    if noise_rms <= 1e-8:
        return signal
    signal_rms = np.sqrt(np.mean(signal ** 2))
    snr_db = rng.uniform(*NOISE_SNR_DB)
    mixed = signal + noise * (signal_rms / (noise_rms * 10 ** (snr_db / 20)))
    return (mixed / max(1.0, np.max(np.abs(mixed)))).astype(signal.dtype, copy=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=PUBLIC_DATA)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "models" / CHECKPOINT_NAME)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--group-training-clips", action="store_true",
                        help="Batch training_group members together and normalize CTC loss by parent transcript length.")
    parser.add_argument("--background-noise", type=Path,
                        help="Mix this 16 kHz mono background recording into a portion of the training clips.")
    parser.add_argument("--resume", action="store_true", help="Resume from last.ckpt in the output directory.")
    parser.add_argument("--train", action="store_true", help="Explicitly start training. Otherwise check the inputs.")
    args = parser.parse_args()

    train, validation = load_data(args.dataset)
    if args.group_training_clips and any(not row.get("training_group") for row in train):
        parser.error("--group-training-clips requires training_group in every training entry")
    print(f"Training: {len(train)} clips; validation: {len(validation)} clips")
    read_audio(train[0]["audio_filepath"])
    read_audio(validation[0]["audio_filepath"])
    background = None
    if args.background_noise is not None:
        background = read_audio(args.background_noise)
        min_length = round(max(row["duration"] for row in train) * RATE)
        if len(background) < min_length or not np.isfinite(background).all() or np.ptp(background) == 0:
            parser.error("Background noise must be nonconstant, finite and at least as long as the longest training clip")
        print(f"Training noise: probability {NOISE_PROBABILITY:g}, SNR {NOISE_SNR_DB[0]:g}–{NOISE_SNR_DB[1]:g} dB",
              flush=True)
    if not args.checkpoint.is_file():
        parser.error(f"Original AI4Bharat .nemo checkpoint missing: {args.checkpoint}")
    if not args.train:
        print("Data and checkpoint path checked. No training started.")
        return
    if args.output is None or args.epochs < 1:
        parser.error("Training requires --output and at least one epoch")
    if args.resume:
        if not (args.output / "last.ckpt").is_file():
            parser.error("--resume requires last.ckpt in the output directory")
    else:
        ensure_empty_folder(args.output)
    train_model(args, train, validation, background)


def train_model(args, train, validation, background=None):
    import pytorch_lightning as pl
    import torch
    import torch.nn.functional as F
    from nemo.collections.asr.models import ASRModel
    from pytorch_lightning.callbacks import Callback, ModelCheckpoint
    from torch.nn.utils.rnn import pad_sequence
    from torch.utils.data import DataLoader, Dataset

    if not torch.cuda.is_available():
        raise RuntimeError("Use a CUDA-enabled installation of the AI4Bharat NeMo fork")
    pl.seed_everything(TRAIN_SEED)
    model = ASRModel.restore_from(str(args.checkpoint), map_location=torch.device("cpu"))
    if not hasattr(model, "ctc_decoder"):
        raise ValueError("Expected the AI4Bharat hybrid checkpoint with a CTC head")
    tokenizer = model.tokenizer
    vocab = tokenizer.tokenizers_dict["ta"]
    start = tokenizer.token_id_offset["ta"]
    classes = list(range(start, start + len(vocab.vocab)))
    blank = model.ctc_decoder.num_classes_with_blank - 1
    if classes[-1] >= blank:
        raise ValueError("Tamil vocabulary overlaps the CTC blank")
    # Reuse the Tamil tokenizer and the trained CTC head from the hybrid checkpoint.
    model.requires_grad_(False)
    model.encoder.requires_grad_(True)
    model.ctc_decoder.requires_grad_(True)

    class TamilDataset(Dataset):
        def __init__(self, rows, noise=None, grouped=False):
            self.rows = [(row, vocab.text_to_ids(row["text"])) for row in rows]
            groups = defaultdict(list)
            for row, ids in self.rows:
                groups[row["training_group"] if grouped else row["id"]].append((row, ids))
            self.groups = list(groups.values())
            self.noise = noise
            self.epoch = 0
            if any(not ids or min(ids) < 0 or max(ids) >= len(classes) for _, ids in self.rows):
                raise ValueError("A reference does not produce valid Tamil CTC targets")

        def __len__(self):
            return len(self.groups)

        def __getitem__(self, index):
            result = []
            for part, (row, ids) in enumerate(self.groups[index]):
                signal = read_audio(row["audio_filepath"])
                if self.noise is not None:
                    seed = (TRAIN_SEED, self.epoch, index) if part == 0 else (TRAIN_SEED, self.epoch, index, part)
                    rng = np.random.default_rng(seed)
                    if rng.random() < NOISE_PROBABILITY:
                        signal = add_background_noise(signal, self.noise, rng)
                result.append((torch.from_numpy(signal), torch.tensor(ids), row["text"]))
            return result

    def collate(examples):
        audio, ids, text = zip(*(item for group in examples for item in group))
        weights = [1 / (len(examples) * sum(len(item[1]) for item in group))
                   for group in examples for _ in group]
        return (pad_sequence(audio, batch_first=True), torch.tensor([len(signal) for signal in audio]),
                torch.cat(ids), torch.tensor([len(seq) for seq in ids]), torch.tensor(weights), text)

    class TrainingProgress(Callback):
        def on_train_epoch_start(self, trainer, module):
            from tqdm import tqdm

            training_data.epoch = trainer.current_epoch
            self.started = time.monotonic()
            self.bar = tqdm(
                total=trainer.num_training_batches,
                desc=f"Epoch {trainer.current_epoch + 1}/{trainer.max_epochs}",
                unit="batch", dynamic_ncols=True, mininterval=1,
            )
            write_status({
                "phase": "train", "epoch": trainer.current_epoch + 1, "epochs": trainer.max_epochs,
                "batch": 0, "batches": trainer.num_training_batches, "updates": trainer.global_step,
            })

        def on_train_batch_end(self, trainer, module, outputs, batch, batch_index):
            self.bar.update()
            if (batch_index + 1) % 25 == 0:
                loss = float(outputs["loss"].detach().cpu()) * trainer.accumulate_grad_batches
                self.bar.set_postfix(loss=f"{loss:.3f}", updates=trainer.global_step)
                elapsed = time.monotonic() - self.started
                write_status({
                    "phase": "train", "epoch": trainer.current_epoch + 1, "epochs": trainer.max_epochs,
                    "batch": batch_index + 1, "batches": trainer.num_training_batches,
                    "updates": trainer.global_step,
                    "epoch_eta_seconds": round(elapsed * (trainer.num_training_batches / (batch_index + 1) - 1)),
                })

        def on_train_epoch_end(self, trainer, module):
            self.bar.close()

        def on_exception(self, trainer, module, exception):
            if hasattr(self, "bar"):
                self.bar.close()

    def write_status(status):
        path = args.output / "progress.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(status) + "\n", encoding="utf-8")
        temporary.replace(path)

    class CTCFineTuner(pl.LightningModule):
        def __init__(self):
            super().__init__()
            self.asr = model
            self.register_buffer("ctc_indices", torch.tensor(classes + [blank]))
            self.validation_counts = [0, 0, 0, 0]
            history = args.output / "validation.jsonl"
            self.best_wer = min(
                (json.loads(line)["wer"] for line in history.read_text(encoding="utf-8").splitlines()),
                default=float("inf"),
            ) if args.resume and history.exists() else float("inf")

        def ctc(self, batch):
            audio, lengths, targets, target_lengths, _, _ = batch
            encoded, encoded_lengths = self.asr(input_signal=audio, input_signal_length=lengths)
            log_probs = self.asr.ctc_decoder(encoder_output=encoded)
            log_probs = log_probs.index_select(-1, self.ctc_indices).float().log_softmax(dim=-1)
            return log_probs, encoded_lengths, targets, target_lengths

        def training_step(self, batch, batch_index):
            log_probs, lengths, targets, target_lengths = self.ctc(batch)
            per_clip_loss = F.ctc_loss(log_probs.transpose(0, 1), targets, lengths, target_lengths,
                                      blank=len(classes), zero_infinity=not args.group_training_clips, reduction="none")
            if args.group_training_clips and not torch.isfinite(per_clip_loss).all():
                raise ValueError("A grouped training clip produced a nonfinite CTC loss")
            loss = (per_clip_loss * batch[-2]).sum()
            self.log("train_loss", loss, batch_size=len(lengths))
            return loss

        def on_validation_epoch_start(self):
            self.validation_counts = [0, 0, 0, 0]
            if not self.trainer.sanity_checking:
                write_status({"phase": "validation", "epoch": self.current_epoch + 1, "epochs": args.epochs})

        def validation_step(self, batch, batch_index):
            log_probs, lengths, _, _ = self.ctc(batch)
            for reference, frames, length in zip(
                batch[-1], log_probs.argmax(-1).cpu().tolist(), lengths.tolist(), strict=True
            ):
                frames = frames[:length]
                ids = [value for i, value in enumerate(frames)
                       if value != len(classes) and (i == 0 or frames[i-1] != value)]
                counts = error_counts(reference, vocab.ids_to_text(ids))
                self.validation_counts = [a + b for a, b in zip(self.validation_counts, counts)]

        def on_validation_epoch_end(self):
            scores = error_rates(self.validation_counts)
            self.log("val_wer", scores["wer"], prog_bar=True)
            self.log("val_cer", scores["cer"], prog_bar=True)
            if not self.trainer.sanity_checking:
                result = {"epoch": self.current_epoch + 1, **scores}
                print(f"Validation Epoch {result['epoch']}: WER {scores['wer']:.2f} %, CER {scores['cer']:.2f} %",
                      flush=True)
                if scores["wer"] < self.best_wer:
                    self.best_wer = scores["wer"]
                    pending = args.output / ".best.nemo"
                    self.asr.save_to(str(pending))
                    pending.replace(args.output / "best.nemo")
                with (args.output / "validation.jsonl").open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(result) + "\n")

        def configure_optimizers(self):
            return torch.optim.AdamW((p for p in self.parameters() if p.requires_grad), lr=3e-5)

    args.output.mkdir(parents=True, exist_ok=True)
    training_data = TamilDataset(train, background, grouped=args.group_training_clips)
    group_generator = torch.Generator().manual_seed(TRAIN_SEED) if args.group_training_clips else None
    training_loader = DataLoader(training_data, batch_size=2, shuffle=True, collate_fn=collate,
                                 generator=group_generator)
    validation_loader = DataLoader(TamilDataset(validation), batch_size=2, collate_fn=collate)
    trainer = pl.Trainer(accelerator="gpu", devices=1, max_epochs=args.epochs,
                         precision="bf16-mixed" if torch.cuda.is_bf16_supported() else "32-true",
                         accumulate_grad_batches=4, gradient_clip_val=1.0,
                         enable_progress_bar=False, logger=False, default_root_dir=str(args.output),
                         callbacks=[TrainingProgress(), ModelCheckpoint(
                             dirpath=str(args.output), save_last=True, save_top_k=0
                         )])
    resume_path = str(args.output / "last.ckpt") if args.resume else None
    trainer.fit(CTCFineTuner(), training_loader, validation_loader, ckpt_path=resume_path)
    write_status({"phase": "complete", "epochs": args.epochs, "updates": trainer.global_step})


if __name__ == "__main__":
    main()
