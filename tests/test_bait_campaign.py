import pytest

from scripts.bait_campaign import annotation_scores, read_rows

# Duas conversas: o burlão (contexto, «-») e três respostas dela, uma boa nos três critérios.
SHEET_SAVED_BY_LIBREOFFICE = """﻿cenario;semente;mensagem;quem;texto;personagem;coerente;responde
parcel;42;1;scammer;Pague já;-;-;-
parcel;42;2;victim;Ai filho;1;1;1
parcel;42;4;victim;A couve;1;0; 1
mbway;42;2;victim;Hein?;0;0;0
"""


def write_sheet(tmp_path, content):
    path = tmp_path / "annotation.csv"
    path.write_text(content, encoding="utf-8")
    return path


def test_a_sheet_saved_with_semicolons_and_bom_is_read_and_scored(tmp_path):
    rows = read_rows(write_sheet(tmp_path, SHEET_SAVED_BY_LIBREOFFICE))
    scores = annotation_scores(rows)
    assert scores["conversations"] == 2 and scores["answers"] == 3   # as do burlão não contam
    assert scores["personagem"] == pytest.approx(2 / 3)
    assert scores["coerente"] == pytest.approx(1 / 3)
    assert scores["responde"] == pytest.approx(2 / 3)                # « 1» com espaço conta
    assert scores["all_three"] == pytest.approx(1 / 3)


def test_a_missing_mark_stops_the_count_and_says_where(tmp_path):
    incomplete = SHEET_SAVED_BY_LIBREOFFICE.replace("mbway;42;2;victim;Hein?;0;0;0", "mbway;42;2;victim;Hein?;0;;0")
    with pytest.raises(SystemExit, match="mbway/42/2"):
        annotation_scores(read_rows(write_sheet(tmp_path, incomplete)))
