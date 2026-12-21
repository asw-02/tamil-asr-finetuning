# Sri Lankan Tamil sermon evaluation

## Score text pairs without model access

Use Python 3.11 from the repository root. Save one UTF-8 JSON object per line in a local file named `pairs.jsonl`. IDs must be unique nonempty strings. A missing prediction should be represented by an empty string. These examples are synthetic.

```json
{"id":"spacing","reference":"எங்கள்மீது","prediction":"எங்கள் மீது"}
{"id":"dialect","reference":"நாங்கள்","prediction":"நாங்க"}
{"id":"substitution","reference":"இன்று காலை","prediction":"இன்று மாலை"}
```

```sh
python -m finetuning.score_pairs pairs.jsonl
```

Expect four reference words, four strict word edits and one adjusted edit. Strict WER is 100% and adjusted WER is 25% on this deliberately small example. CER counts three edits over 26 non-space Unicode code points.

Word and character edit counts are summed across utterances before division by the total reference length. The [Tamil rules](../finetuning/tamil_equivalence.py) accept matching character sequences across word boundaries and ten explicit variant pairs. The [aggregate results](https://huggingface.co/datasets/Asw02/SriLankanTamilChristianSermon-ASR-figures/resolve/main/benchmarks/comparison.csv) give denominators for each comparison. Private evaluation audio and individual transcripts are excluded.

## Transcribe a recording after approval

Read the [model card and evaluation terms](https://huggingface.co/Asw02/SriLankanTamilChristianSermon-ASR) and request access. Use a separate Python 3.11 environment and a download directory outside this checkout. The following commands download the ONNX inference package, including model files, only to your computer.

```sh
python -m pip install -U huggingface_hub
hf auth login
hf download Asw02/SriLankanTamilChristianSermon-ASR --local-dir ../sri-lankan-tamil-asr --exclude "*.nemo"
cd ../sri-lankan-tamil-asr
python -m pip install --only-binary=:all: -r requirements.txt
python -X utf8 transcribe.py sermon.mp3 -o sermon.txt --all
```

Replace the input path with a recording you may process. Speech timestamps are approximate. Verify cuts, quotations and language switches manually. Do not commit credentials, recordings, transcripts or downloaded artifacts.
