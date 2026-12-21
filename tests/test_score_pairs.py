import json
import sys

import pytest

from finetuning.score_pairs import aggregate, main, score


def test_corpus_counts_and_spacing():
    rows = [score("எங்கள்மீது", "எங்கள் மீது"),
            score("நாங்கள்", "நாங்க"),
            score("இன்று காலை", "இன்று மாலை")]
    result = aggregate(rows)
    assert (result["words"], result["errors"], result["adjusted_errors"]) == (4, 4, 1)
    assert result["wer"] == 100
    assert result["adjusted_wer"] == 25
    assert result["cer"] == pytest.approx(300 / 26)


def test_missing_speech_and_no_reference():
    assert aggregate([score("இன்று காலை", "")])["adjusted_wer"] == 100
    with pytest.raises(ValueError):
        aggregate([score("", "இன்று")])
    with pytest.raises(ValueError):
        aggregate([])


def test_cli_rejects_duplicate_ids(tmp_path, monkeypatch, capsys):
    path = tmp_path / "pairs.jsonl"
    row = json.dumps({"id": "1", "reference": "அது", "prediction": "அது"}) + "\n"
    path.write_text(row, encoding="utf-8-sig")
    monkeypatch.setattr(sys, "argv", ["score_pairs", str(path)])
    main()
    assert json.loads(capsys.readouterr().out)["wer"] == 0
    path.write_text(row * 2, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        main()
