import os
from pathlib import Path

import pandas as pd
import pytest

from ephys_analysis.metadata import (build_cell_master, find_abf_files, find_recording_book, is_recording_book,
                                     make_recording_id, match_recordings, normalise_key, sha256_file, unique_files)


def recs(*stems, folders=None):
    folders = folders or ["d"] * len(stems)
    return pd.DataFrame({"recording_id": [f"{s}__{i}" for i, s in enumerate(stems)],
                         "recording_stem": list(stems), "abf_filename": [s + ".abf" for s in stems],
                         "original_path": [f"/{f}/{s}.abf" for f, s in zip(folders, stems)]})


def book(rows):
    return {"recording_log": pd.DataFrame(rows, columns=["Recording Name", "Cell Tag", "Animal ID", "Slice", "Protocol"])}


def test_normalise_key():
    assert normalise_key("X_0001.abf ") == "x_0001"
    assert normalise_key(r"C:\a\X_0001.ABF") == "x_0001"
    assert normalise_key(None) == ""
    assert normalise_key("20261110_5254_A__0000") == normalise_key("20261110_5254_A_0000")
    assert normalise_key("c_A_0001") != normalise_key("c_A_0010")


def test_recording_id_from_content_not_folder(tmp_path):
    (tmp_path / "day1").mkdir(); (tmp_path / "day2").mkdir(); (tmp_path / "moved").mkdir()
    a, b, c = tmp_path / "day1" / "c_0000.abf", tmp_path / "day2" / "c_0000.abf", tmp_path / "moved" / "c_0000.abf"
    a.write_bytes(b"one"); b.write_bytes(b"two"); c.write_bytes(b"one")
    rid = lambda p: make_recording_id(p, sha256_file(p))
    assert rid(a) != rid(b)                     # same name, different content: different ids
    assert rid(a) == rid(c)                     # same content in another folder: same id
    assert rid(a).startswith("c_0000__") and len(rid(a)) == len("c_0000__") + 8


def test_identical_copies_counted_once(tmp_path):
    for folder, name, data in [("study/day1", "x_0000.abf", b"A"), ("study/day1", "x_0001.abf", b"B"),
                               ("example", "x_0000.abf", b"A"), ("study/day2", "X_0002.ABF", b"C")]:
        (tmp_path / folder).mkdir(parents=True, exist_ok=True)
        (tmp_path / folder / name).write_bytes(data)
    files = find_abf_files(tmp_path)
    assert len(files) == 4                      # any depth, any case of the extension
    kept, copies = unique_files(files, tmp_path, log=lambda *_: None)
    assert len(kept) == 3
    assert [v for v in copies.values()] == [["study/day1/x_0000.abf"]]   # first by path is kept
    assert kept[0][0].parts[-2] == "example"


def test_underscore_normalised_match_is_reported():
    r = recs("d_A__0000", "d_A_0001")
    b = book([["d_A_0000", "d_A", "M1", "S1", "A1"], ["d_A_0001", "d_A", "M1", "S1", "A3"]])
    out, unmatched = match_recordings(r, b)
    out = out.set_index("recording_stem")
    assert (out["match_status"] == "matched").all() and len(unmatched) == 0
    assert out.loc["d_A__0000", "book_name_normalised"] == "d_A_0000"
    assert out.loc["d_A_0001", "book_name_normalised"] == ""
    assert "underscores" in out.loc["d_A__0000", "match_note"]
    assert out.loc["d_A__0000", "cell_tag"] == "d_A"


def _book_file(path, key="Recording Name", sheet="Recording Log"):
    pd.DataFrame({key: ["x_0000"], "Cell Tag": ["x"]}).to_excel(path, sheet_name=sheet, index=False)


def test_find_recording_book(tmp_path):
    data = tmp_path / "data"; (data / "sub").mkdir(parents=True)
    with pytest.raises(FileNotFoundError):
        find_recording_book("auto", data, tmp_path)
    pd.DataFrame({"a": [1]}).to_excel(data / "other.xlsx", index=False)          # not a book
    _book_file(data / "sub" / "my book (1).xlsx")
    p, others, how = find_recording_book("auto", data, tmp_path)
    assert p.name == "my book (1).xlsx" and others == [] and how == "auto-detected"
    old = data / "old_book.xlsx"; _book_file(old)
    os.utime(old, (1_000_000_000, 1_000_000_000))                                   # older
    p, others, how = find_recording_book("auto", data, tmp_path)
    assert p.name == "my book (1).xlsx" and [o.name for o in others] == ["old_book.xlsx"] and "newest of 2" in how
    p, others, how = find_recording_book("data/old_book.xlsx", data, tmp_path)      # named file wins
    assert p.name == "old_book.xlsx" and how == "named in config"
    with pytest.raises(FileNotFoundError):
        find_recording_book("data/missing.xlsx", data, tmp_path)
    _book_file(data / "wrong_key.xlsx", key="Name")                                 # key column missing
    assert not is_recording_book(data / "wrong_key.xlsx")


def test_match_outcomes():
    r = recs("c_A_0000", "c_A_0001", "c_A_0002", "dup_0000", "dup_0000", folders=list("dddxy"))
    b = book([["c_A_0000", "c_A", "M1", "S1", "A1"],
              ["c_A_0001", "c_A", "M1", "S1", "A3"], ["c_A_0001", "c_A", "M1", "S1", "A4"],
              ["dup_0000", "dup", "M1", "S1", "A1"],
              ["only_in_book", "z", "M1", "S1", "A1"]])
    out, unmatched = match_recordings(r, b)
    st = dict(zip(out["recording_stem"] + out["recording_id"].str[-1], out["match_status"]))
    assert st["c_A_00000"] == "matched"
    assert st["c_A_00011"] == "duplicate_book_entry"
    assert st["c_A_00022"] == "unmatched_abf"
    assert st["dup_00003"] == st["dup_00004"] == "duplicate_filename"
    assert len(out) == 5                                    # no rows lost or multiplied
    # book fields merged only for the unique match
    assert out.loc[out["match_status"] != "matched", "Protocol"].isna().all()
    # Cell Tag never invented from the filename
    missing = out[out["match_status"] != "matched"]
    assert missing["cell_tag"].isna().all()
    assert (missing["cell_tag_source"] == "missing").all()
    assert "c_A" in set(out["cell_tag_candidate_from_filename"])
    assert "only_in_book" in set(unmatched["Recording Name"])


def test_cell_master_links_recordings_and_flags_conflicts():
    rm = pd.DataFrame({"cell_tag": ["c1", "c1", "c2", None],
                       "recording_id": ["r1", "r2", "r3", "r4"], "recording_stem": ["a", "b", "c", "d"],
                       "abf_filename": ["a.abf", "b.abf", "c.abf", "d.abf"],
                       "Animal ID": ["M1", "M2", "M1", "M1"], "abf_family": ["membrane_test", "ramp", "ramp", "ramp"],
                       "classification_status": ["confirmed", "mismatch", "confirmed", "confirmed"]})
    cm = build_cell_master(rm).set_index("cell_tag")
    assert list(cm.index) == ["c1", "c2"]
    assert cm.loc["c1", "n_recordings"] == 2
    assert cm.loc["c1", "recording_ids"] == "r1 | r2"
    assert cm.loc["c1", "metadata_conflicts"] == "Animal ID"
    assert cm.loc["c1", "n_needing_review"] == 1
