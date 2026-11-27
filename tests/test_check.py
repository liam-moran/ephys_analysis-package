"""Preflight check (python -m ephys_analysis.check): synthetic repositories, no real ABFs needed."""

import shutil

import pandas as pd

from conftest import ROOT
from ephys_analysis import check


def make_repo(tmp_path, book_rows=(("x_A_0000", "x_A"),), files=(("day1/x_A__0000.abf", b"1"),), decisions=None):
    """Minimal repository: the real 01 / 02 configs, a data folder, a book and fake ABF files."""
    repo = tmp_path / "repo"
    for p in ("01_ephys_meta-org", "02_ephys_anomaly-fix"):
        (repo / p).mkdir(parents=True)
        shutil.copy(ROOT / p / "config.yaml", repo / p / "config.yaml")
    data = repo / "data"
    for rel, content in files:
        (data / rel).parent.mkdir(parents=True, exist_ok=True)
        (data / rel).write_bytes(content)
    data.mkdir(exist_ok=True)
    if book_rows is not None:
        log = pd.DataFrame(book_rows, columns=["Recording Name", "Cell Tag"])
        for c in ("Animal ID", "Slice", "Date Recorded", "Protocol"):
            log[c] = ""
        with pd.ExcelWriter(data / "any name (1).xlsx") as xw:
            log.to_excel(xw, sheet_name="Recording Log", index=False)
            pd.DataFrame({"Animal ID": []}).to_excel(xw, sheet_name="Animals", index=False)
            pd.DataFrame({"Animal ID": [], "Slice": []}).to_excel(xw, sheet_name="Slices", index=False)
    if decisions is not None:
        pd.DataFrame(decisions).to_excel(repo / "02_ephys_anomaly-fix" / "decisions.xlsx", index=False)
    return repo


def levels(res, word):
    return [lvl for lvl, msg in res if word in msg]


def test_ready_repository_passes_and_reports_normalised_names(tmp_path):
    res = check.check_data(make_repo(tmp_path))
    assert check.FAIL not in [l for l, _ in res]
    assert levels(res, "recording book: any name (1).xlsx") == [check.OK]
    assert levels(res, "repeated underscores") == [check.OK]
    assert levels(res, "1 of 1 recordings found") == [check.OK]


def test_missing_book_fails(tmp_path):
    res = check.check_data(make_repo(tmp_path, book_rows=None))
    assert res[-1][0] == check.FAIL and "No recording book" in res[-1][1]


def test_no_abf_files_fails(tmp_path):
    res = check.check_data(make_repo(tmp_path, files=()))
    assert res[-1][0] == check.FAIL and "no .abf" in res[-1][1]


def test_copies_unmatched_and_missing_tag_warn(tmp_path):
    repo = make_repo(tmp_path, book_rows=(("x_A_0000", "x_A"), ("y_0000", None), ("not_copied_0000", "n")),
                     files=(("day1/x_A__0000.abf", b"1"), ("example/x_A__0000.abf", b"1"),
                            ("day1/y_0000.abf", b"2"), ("day1/extra_0000.abf", b"3")))
    res = check.check_data(repo)
    assert levels(res, "identical copies") == [check.WARN]
    assert levels(res, "not in the book (1): extra_0000") == [check.WARN]
    assert levels(res, "no ABF in data/") == [check.WARN]
    assert levels(res, "have no Cell Tag: y_0000") == [check.WARN]


def test_stale_decisions_reported(tmp_path):
    rows = {"recording_id": ["x_A__0000__oldhash", "gone_0000__oldhash"], "flag": ["f", "f"],
            "abf_filename": ["x_A__0000.abf", "gone_0000.abf"]}
    res = check.check_data(make_repo(tmp_path, decisions=rows))
    msg = [m for _, m in res if m.startswith("decisions.xlsx")][0]
    assert "2 rows have an old recording_id; 1 will be re-keyed" in msg and "1 match no recording" in msg


def test_environment_check_runs():
    res = check.check_environment(ROOT)
    assert any("ephys_analysis imported" in m for _, m in res)
    assert check._version_tuple("2.5.4") > check._version_tuple("2.0") > check._version_tuple("1.24")
