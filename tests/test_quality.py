"""Recording quality from the recording book: Remove (excluded, nothing else done), Unsure (one
extra decision-sheet row), Good / not rated (as usual)."""

import numpy as np
import pandas as pd
import pytest

from conftest import ROOT
from ephys_analysis import anomaly_fix as af
from ephys_analysis.anomalies import book_quality, quality_detail
from ephys_analysis.utils import load_config

META = load_config(ROOT / "01_ephys_meta-org")
CFG = load_config(ROOT / "02_ephys_anomaly-fix")
COL = META["recording_book"]["columns"]["quality"]


@pytest.mark.parametrize("value,expected", [("Remove", "remove"), (" remove ", "remove"), ("Unsure", "unsure"),
                                            ("GOOD", "good"), ("", ""), (None, ""), (np.nan, ""), ("maybe", "")])
def test_book_quality(value, expected):
    assert book_quality({COL: value}, META) == expected


def test_book_quality_without_a_column_setting():
    cfg = {**META, "recording_book": {**META["recording_book"], "columns": {}}}
    assert book_quality({COL: "Remove"}, cfg) == ""


def test_quality_detail_quotes_the_comments():
    d = quality_detail({COL: "Unsure", "Protocol Comments": "No sag, subthreshold activity?",
                        "Cell Health & Problems": np.nan}, META)
    assert d.startswith(f"{COL} = Unsure") and "No sag, subthreshold activity?" in d and "Cell Health" not in d


def recs():
    return pd.DataFrame({"recording_id": ["r_remove", "r_unsure", "r_good"], "abf_filename": ["a.abf", "b.abf", "c.abf"],
                         "abf_family": ["spontaneous"] * 3, "adc_kinds": ["voltage | voltage"] * 3, "command_dac": ["1"] * 3,
                         "cell_tag": ["c1"] * 3, "label": [""] * 3, "clamp_mode": ["current_clamp"] * 3,
                         "sweep_count": [1] * 3, "total_duration_s": [180.0] * 3})


def flags():
    rows = [("r_remove", "book_quality_remove", "review"), ("r_remove", "mains_noise", "review"),
            ("r_unsure", "book_quality_unsure", "review"), ("r_unsure", "duplicated_voltage_no_current", "needs_fix"),
            ("r_good", "duplicated_voltage_no_current", "needs_fix")]
    return pd.DataFrame([{"recording_id": r, "abf_filename": r + ".abf", "flag": f, "severity": s, "detail": "d",
                          "value": np.nan} for r, f, s in rows])


def test_remove_is_excluded_without_decisions():
    auto = af.auto_resolve(recs(), flags(), CFG)
    assert ("r_remove", "book_quality_remove", "exclude") in set(zip(auto.recording_id, auto.flag, auto.action))
    pend = af.pending_flags(flags(), auto)
    assert "r_remove" not in set(pend["recording_id"])            # nothing to decide for a removed recording
    assert set(zip(pend.recording_id, pend.flag)) == {("r_unsure", "book_quality_unsure")}
    status, issues = af.resolve(recs(), flags(), auto, af.validate_decisions(pd.DataFrame(columns=af.SHEET_COLUMNS), CFG))
    st = status.set_index("recording_id")["state"]
    assert st["r_remove"] == "excluded" and st["r_unsure"] == "pending" and st["r_good"] == "ready"


@pytest.mark.parametrize("decision,value,state", [("accept", "", "ready"), ("exclude", "unclear recording", "excluded"),
                                                  ("keep_until_s", "60", "ready")])
def test_unsure_row_decisions(decision, value, state):
    row = {**{c: "" for c in af.SHEET_COLUMNS}, "recording_id": "r_unsure", "abf_filename": "b.abf",
           "flag": "book_quality_unsure", "allowed_actions": ", ".join(CFG["actions"]["book_quality_unsure"]["allowed"]),
           "decision": decision, "value": value if decision != "exclude" else "",
           "note": value if decision == "exclude" else ""}
    sheet = af.validate_decisions(pd.DataFrame([row]), CFG, recs())
    assert sheet["decision_status"].iloc[0] == "ok"
    auto = af.auto_resolve(recs(), flags(), CFG)
    status, _ = af.resolve(recs(), flags(), auto, sheet)
    st = status.set_index("recording_id")
    assert st.loc["r_unsure", "state"] == state
    if decision == "keep_until_s":
        assert st.loc["r_unsure", "keep_until_s"] == 60.0
