"""Evaluate short Tamil utterances. No dependencies outside Python 3.10+."""
import argparse
import json
from pathlib import Path

from benchmark_asr import normalize, distance
from finetuning.tamil_equivalence import evaluate


def score(reference, prediction):
    x, y = normalize(reference), normalize(prediction)
    a, b = x.replace(" ", ""), y.replace(" ", "")
    return (len(x.split()), distance(x.split(), y.split()),
            evaluate(x, y)["e"], len(a), distance(a, b))


def aggregate(rows):
    if not rows:
        raise ValueError("No clips")
    n, strict, adjusted, chars, edits = map(sum, zip(*rows, strict=True))
    if not n or not chars:
        raise ValueError("No reference words")
    return dict(clips=len(rows), words=n, errors=strict, adjusted_errors=adjusted,
                characters=chars, character_errors=edits, wer=100*strict/n,
                adjusted_wer=100*adjusted/n, cer=100*edits/chars)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path)
    args = parser.parse_args()
    seen, rows = set(), []
    with args.pairs.open(encoding="utf-8-sig") as file:
        for i, line in enumerate(file, 1):
            item = json.loads(line)
            if not all(isinstance(item.get(k), str) for k in ("id", "reference", "prediction")):
                raise ValueError(f"Expected string id, reference and prediction at line {i}")
            if not item["id"].strip() or item["id"] in seen:
                raise ValueError(f"Empty or duplicate ID at line {i}")
            seen.add(item["id"])
            rows.append(score(item["reference"], item["prediction"]))
    print(json.dumps(aggregate(rows), indent=2))


if __name__ == "__main__":
    main()
