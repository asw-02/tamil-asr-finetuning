from finetuning.training_dashboard import render


def test_training_dashboard_uses_english_phase_names(tmp_path):
    folder = tmp_path / "whisper-small"
    folder.mkdir()
    (folder / "progress.json").write_text(
        '{"phase":"Validation","validation_clips":12,"validated":3,"epoch":1}', encoding="utf-8"
    )
    page, done = render(tmp_path, {
        "dataset": str(tmp_path),
        "jobs": [{"model": "whisper-small", "epochs": 3, "status": "running"}],
    })
    assert not done
    assert "Training progress" in page and "Validated clips" in page
    assert "Epoch 1 of 3" in page
