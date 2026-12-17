import pytest

from finetuning.prepare_sermon_training import Segment, read_timestamped_segments, segments_from


def test_mixed_timestamps_keep_inline_text_with_its_range(tmp_path):
    path = tmp_path / "sermon.txt"
    path.write_text(
        "4 – 9 s: வணக்கம்\n\n"
        "[00:10 - 00:17] தமிழ்\n"
        "வேதாகமம். [00:01:02–00:01:06] 5 வசனம்.\n"
        "[01:02:06—01:02:10] ஆமென்.",
        encoding="utf-8-sig",
    )

    assert read_timestamped_segments(path) == [
        Segment(4, 9, "வணக்கம்"),
        Segment(10, 17, "தமிழ்\nவேதாகமம்."),
        Segment(62, 66, "5 வசனம்."),
        Segment(3726, 3730, "ஆமென்."),
    ]
    assert segments_from(path) == [
        Segment(4, 9, "வணக்கம்"),
        Segment(10, 17, "தமிழ் வேதாகமம்."),
        Segment(62, 66, "ஐந்து வசனம்."),
        Segment(3726, 3730, "ஆமென்."),
    ]


def test_rejects_an_overlapping_inline_timestamp(tmp_path):
    path = tmp_path / "sermon.txt"
    path.write_text("[00:00:02–00:00:05] தமிழ் [00:00:04–00:00:09] ஆமென்.", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid segment"):
        read_timestamped_segments(path)
