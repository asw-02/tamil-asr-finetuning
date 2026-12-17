import io
import json
import wave

import pytest

np = pytest.importorskip("numpy")
pa = pytest.importorskip("pyarrow")
sf = pytest.importorskip("soundfile")
pytest.importorskip("scipy")
from finetuning import prepare_open_bible as bible
from finetuning.common import load_data, read_audio


def sample(chapter, verse, text, frequency, duration=1, book="John"):
    data = io.BytesIO()
    signal = np.sin(np.arange(int(duration*48000)) * frequency * 2*np.pi/48000)*0.4
    sf.write(data, np.column_stack((signal,signal)), 48000, format="WAV", subtype="PCM_16")
    return dict(audio={"path":f"{chapter}_{verse}.wav","bytes":data.getvalue()},
                text=text, book=book, chapter=str(chapter), verse=str(verse), speaker_id="speaker",
                duration_seconds=float(duration), testament="Testament")


def test_convert_holdouts_and_project_loader(tmp_path, monkeypatch):
    folder = tmp_path / "raw_data/tamil_bible_audio/parquet/Tamil"
    folder.mkdir(parents=True)
    records = [
        sample(1,1,"ஆதியிலே",230,book="Genesis"),
        sample(1,1,"வானம்",240),
        sample(2,1,"பூமி",250),
        sample(3,1,"  தேவன்  ",260),
        sample(4,1,"எண் 5",270),
        sample(4,2,"நீண்ட வசனம்",280,26),
        sample(5,1,"ஆதியிலே",290),
        sample(6,1,"மறுபடியும்",260),
    ]
    bible.pq.write_table(pa.Table.from_pylist(records),folder/"train-00000-of-00001.parquet")
    out = tmp_path/"training_data"/bible.VERSION
    monkeypatch.setattr(bible,"protected",lambda root:({1},set(),set()))
    files, meta = bible.inventory(tmp_path,out)
    bible.shard_job((0,files[0],out))
    sets = bible.materialize(tmp_path,out,meta)
    bible.verify(tmp_path,out,files,2)
    train, val = load_data(out)
    assert len(sets["held_out"]) == 1
    assert len(sets["review"]) == 4
    assert len(train) + len(val) == 3
    assert all(len(read_audio(r["audio_filepath"])) == 16000 for r in train+val)
    assert {r["chapter"] for r in train}.isdisjoint(r["chapter"] for r in val)
    summary = json.loads((out/"summary.json").read_text())
    assert summary["all"]["clips"] == 8
    tampered = out/sets["train"][0]["audio_filepath"]
    with tampered.open("r+b") as f:
        f.seek(-2,2)
        f.write(b"XX")
    with pytest.raises(ValueError,match="integrity"):
        bible.verify(tmp_path,out,files,2)


def test_no_overwriting_unrelated_dataset(tmp_path):
    folder = tmp_path / "raw_data/tamil_bible_audio/parquet/Tamil"
    folder.mkdir(parents=True)
    bible.pq.write_table(pa.Table.from_pylist([sample(1,1,"வானம்",220)]),folder/"train-00000-of-00001.parquet")
    out = tmp_path/"existing"
    out.mkdir()
    with pytest.raises(FileExistsError):
        bible.inventory(tmp_path,out)
