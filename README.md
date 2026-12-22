# Tamil ASR Fine-Tuning

Train and evaluate Tamil speech recognition models for Bible readings and sermons. This repository includes data preparation, IndicConformer CTC fine-tuning, Whisper LoRA, checkpoint evaluation and model export.

To transcribe a recording with an existing model, use [Multilingual Sermon ASR](https://github.com/asw-02/multilingual-sermon-asr). You can run each project independently.

## Sri Lankan Tamil Christian Sermon ASR

[Model and access request](https://huggingface.co/Asw02/SriLankanTamilChristianSermon-ASR) · [Public evaluation protocol](https://huggingface.co/datasets/Asw02/SriLankanTamilChristianSermon-ASR-figures/blob/main/benchmarks/methodology.md) · [Score your own transcripts](docs/sermon-evaluation.md)

V11 E3 transcribes Sri Lankan Tamil sermons with IndicConformer CTC and a fixed KenLM beam decoder. The Hugging Face release includes a portable Python decoder and long-recording transcription with TXT, SRT, WebVTT and JSON output. Access to the model files is reviewed individually. The scoring command in this repository works offline without model access.

| Test set | Clips | Strict WER | Adjusted WER | CER |
| --- | ---: | ---: | ---: | ---: |
| Sermons | 389 | 20.47% | 18.53% | 5.55% |
| Same sermons plus Bible readings | 496 | 18.45% | 15.67% | 4.45% |
| Common Voice 22 Tamil, Sri Lanka and Jaffna labels | 196 | 33.46% | 19.82% | 3.56% |

The sermon test uses held-out recordings from three speakers also present in training. The read-speech sample contains only two speakers. Adjusted WER accepts selected variants. Compare it only under the same rules. These results measure short clips and do not assess long-form segmentation.

### Offline V11 E3 Sermon Only

[Request access](https://huggingface.co/Asw02/SriLankanTamilChristianSermon-ASR) · [Browser demo](https://huggingface.co/spaces/Asw02/SriLankanTamilChristianSermon-ASR) · [Training and scoring](https://github.com/asw-02/tamil-asr-finetuning) · [Archive app](https://github.com/asw-02/multilingual-sermon-asr)

![Offline recognition with ONNX Runtime, Tamil CTC and the fixed KenLM sermon decoder](docs/v11-offline.png)

After manual approval, activate a Python 3.11 environment in the repository root. Sign in with the approved Hugging Face account. Keep your read token outside the project. Run the installer once with network access before setting offline mode.

```sh
python -m pip install "huggingface_hub>=1,<3"
hf auth login
python setup_v11.py
python -m pip install -r .models/indic-v11-sermon/requirements.txt
python -X utf8 .models/indic-v11-sermon/transcribe.py sermon.mp3 -o sermon.txt
```

The installer fetches the pinned ONNX export, tokenizer, KenLM 5-gram, Python decoder, scripts and license files. It checks SHA-256 and skips verified files. No NeMo checkpoint or compiler is required. Use a separate directory for older Auto models. The decoder uses beam width 50, LM weight 0.7 and insertion bonus 1.8 on every Tamil segment.

The [demo](https://huggingface.co/spaces/Asw02/SriLankanTamilChristianSermon-ASR) processes 1–60 seconds locally, up to 15 MB. Above 30 seconds it splits at quiet points. For a direct comparison, use the same mono 16 kHz PCM16 WAV of 1–30 seconds and run `python -X utf8 .models/indic-v11-sermon/inference.py clip.wav`. Compare the raw text before punctuation. Long recordings can differ because the archive, browser and command line choose boundaries differently.

## Getting started

Use Python 3.11 in an isolated environment. The test suite checks dataset conversion, timestamp parsing, Tamil normalization, scoring and the training dashboard. It runs on CPU without downloading weights.

```sh
git clone https://github.com/asw-02/tamil-asr-finetuning.git
cd tamil-asr-finetuning
python -m venv .venv
# Linux or macOS
source .venv/bin/activate
# In Windows PowerShell use .\.venv\Scripts\Activate.ps1 instead
python -m pip install -r requirements-test.txt
python -m pytest -q
```

For training, follow the [IndicConformer](#indicconformer-tamil-120m) or [Whisper](#whisper-lora) instructions below. The two trainers use different ML dependencies. Each checks inputs first and starts training only when you pass `--train`. Keep recordings, transcripts, alignments, baseline predictions and model weights outside Git.

## Dataset format

The data root defaults to `./tamil_data` on all platforms. Override it with `ASR_DATA_ROOT`. The trainers also accept explicit dataset and checkpoint paths.

A dataset directory contains `train.jsonl`, `validation.jsonl` and the referenced WAV files. Each line is a JSON object.

| Field | Requirement |
| --- | --- |
| `id` | Unique clip identifier within its split |
| `audio_filepath` | Relative path inside the dataset directory |
| `duration` | 0.5 to 25 seconds |
| `lang` | `ta` |
| `text` | Nonempty Tamil reference transcript |
| `pcm_sha256` | SHA-256 of raw PCM samples, excluding the WAV header |

Use 16 kHz, mono, 16-bit PCM WAV files. The loader rejects overlapping PCM hashes across training and validation. Keep evaluation speakers and recordings separate when measuring generalization.

### Preparing data

If you already have manifests, skip this section. The following converters expect local source archives and benchmark files for overlap checks. Install SciPy, NumPy and SoundFile for audio processing.

- [FLEURS Tamil](https://huggingface.co/datasets/google/fleurs) uses `training_data/public_sources/fleurs/data/ta_in/` with train and dev TSV files and their `audio/*.tar.gz` archives. [OpenSLR 65](https://openslr.org/65/) uses `training_data/public_sources/openslr65/` with the female and male ZIP archives and line indexes.
- Put a `manifest.jsonl` and its WAV files under each of `test_data/clean_audio/` and `test_data/predigt_audio/`. The overlap check reads `audio_path` and `reference_text` from each entry. Some dataset paths keep their historical German names for compatibility.

```sh
python -m finetuning.prepare_public prepare --root ./tamil_data
python -m finetuning.prepare_public verify --root ./tamil_data
```

For [Open Bible Tamil](https://huggingface.co/datasets/multilingual-tts/open-bible/viewer/Tamil), install PyArrow as well. Place the full set of Tamil Parquet shards under `raw_data/tamil_bible_audio/parquet/Tamil/` in the data root. The clean evaluation set also needs `review.jsonl` and chapter metadata. Run `python -m finetuning.prepare_open_bible --help` for conversion and verification options.

For custom recordings, `prepare_sermon_training` accepts repeated `--recording` arguments with MP3 filenames and matching `transcript_<stem>.txt` files. Legacy `transkript_` filenames also work. Alternatively, `--recordings-manifest` accepts a JSON array with `speaker`, `filename` and `reserve_seconds` to hold out initial material for evaluation.

These research workflows depend on local preprocessing artifacts. Sermon preparation needs FFmpeg, PyTorch, torchaudio MMS forced alignment, uroman, RapidFuzz and matching .pt alignment and .json acoustic prediction caches. Genesis preparation uses Beautiful Soup, chapter audio and HTML, existing chapter alignments and Vakyansh predictions. These caches are specific to the source recordings and are excluded from the repository. See the input arguments with `python -m finetuning.prepare_sermon_training --help` and `python -m finetuning.prepare_genesis_training --help`.

## IndicConformer Tamil 120M

Use a CUDA-enabled Linux environment with [AI4Bharat NeMo](https://github.com/AI4Bharat/NeMo/tree/8dce88cf8e94963e2033c3137f7b9993b51db88a) and the [Tamil hybrid checkpoint](https://huggingface.co/ai4bharat/indicconformer_stt_ta_hybrid_ctc_rnnt_large). Check the dataset and checkpoint path first.

```sh
python -m finetuning.train_indicconformer --dataset ./tamil_data/training_data/public_tamil_v1 --checkpoint ./tamil_data/models/indicconformer_stt_ta_hybrid_rnnt_large.nemo
```

Append `--train --output ./runs/indicconformer` to start training in a new or empty directory. Training updates the encoder and CTC head. The best validation word error rate (WER) determines `best.nemo`. Point [the archive](https://github.com/asw-02/multilingual-sermon-asr#use-a-custom-tamil-checkpoint) to this file. The archive adds Tamil punctuation in a separate step.

## Whisper LoRA

Install CUDA-enabled PyTorch first. Download a local Transformers checkpoint with model weights, configuration and processor for [Whisper Small](https://huggingface.co/openai/whisper-small) or [Large v3](https://huggingface.co/openai/whisper-large-v3).

```sh
python -m pip install -r finetuning/requirements-whisper.txt
python -m finetuning.train_whisper --model small --dataset ./tamil_data/training_data/public_tamil_v1 --checkpoint ./tamil_data/models/openai-whisper-small-train
```

The command checks the data and constructs a sample batch. Append `--train --output ./runs/whisper-small` to train. Use `--model large-v3` with the corresponding checkpoint for the larger model. The trainer saves the best adapter by validation WER and its processor. `finetuning.export_whisper_for_app` merges the adapter and converts the model to CTranslate2 INT8. Conversion and evaluation need `ctranslate2` and `faster-whisper`.

## Comparing checkpoints

The evaluation scripts use a local `selection.json`, the corresponding test WAV files and, where required, baseline results. Run `python -m finetuning.<module> --help` in the relevant environment.

| Module | Purpose |
| --- | --- |
| `evaluate_indicconformer`, `evaluate_whisper_small` | Compare base and fine-tuned checkpoints on the same samples |
| `rescore_tamil_word_boundaries` | Report WER, character error rate and a WER variant that tolerates equivalent word splits |
| `prepare_clip_length_comparison`, `evaluate_clip_length_comparison` | Compare short and long clips from the same source audio using the original experiment layout |
| `training_dashboard` | Render `training-progress.html` from a run directory with `queue.json` and trainer outputs |
