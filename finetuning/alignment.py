"""Helpers for Tamil forced alignment and local Genesis chapter files."""
import json
import re
import subprocess
import unicodedata
from dataclasses import dataclass

import numpy as np

from finetuning.common import RATE, ROOT

RAW = ROOT / "test_data" / "raw_data" / "clean_data_bible_reading_genesis"


@dataclass
class Verse:
    chapter: int
    number: int
    text: str

    @property
    def id(self):
        return f"genesis_{self.chapter:03d}_{self.number:03d}"


def read_verses(chapter, root=RAW):
    from bs4 import BeautifulSoup, Comment

    path = root / "transcripts" / f"{chapter}.htm"
    if not path.exists():
        path = root / "transkription" / f"{chapter}.htm"
    document = BeautifulSoup(path.read_text(encoding="utf-8-sig"), "html.parser")
    verses = []
    for number, marker in enumerate(document.select("span.verse"), 1):
        if marker["id"] != str(number):
            raise ValueError(f"Unexpected verse number in {path}: {marker['id']}")
        parts = []
        for node in marker.next_siblings:
            if node.name == "span" and "verse" in node.get("class", []):
                break
            if isinstance(node, Comment):
                continue
            if node.name is None:
                parts.append(str(node))
            elif node.name == "br":
                parts.append(" ")
            else:
                parts.append(node.get_text(" "))
        reference = " ".join("".join(parts).split())
        if not re.search(r"[\u0b80-\u0bff]", reference):
            raise ValueError(f"No Tamil reference in {path}, verse {number}")
        verses.append(Verse(chapter, number, reference))
    if not verses:
        raise ValueError(f"No verses in {path}")
    return verses


def decode(chapter, root=RAW):
    return np.frombuffer(
        subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(root / "audio" / f"{chapter}.mp3"),
             "-map", "0:a:0", "-ac", "1", "-ar", str(RATE), "-f", "s16le", "pipe:1"],
            check=True, stdout=subprocess.PIPE,
        ).stdout,
        dtype="<i2",
    )


def romanize(romanizer, text):
    latin = romanizer.romanize_string(unicodedata.normalize("NFC", text), lcode="tam")
    latin = "".join(c for c in unicodedata.normalize("NFKD", latin) if not unicodedata.combining(c))
    return re.sub("[^a-z']", "", latin.lower())


def distance(left, right):
    row = list(range(len(right) + 1))
    for index, char in enumerate(left, 1):
        previous = row
        row = [index]
        for column, other in enumerate(right, 1):
            row.append(min(row[-1] + 1, previous[column] + 1, previous[column - 1] + (char != other)))
    return row[-1]


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
