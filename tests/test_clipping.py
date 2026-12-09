"""Clipping a recording in which the cell was lost: detection in 01 (possible_cell_loss),
decisions in 02 (keep_sweeps / keep_until_s, rows added by hand), and the shared clip helpers."""

import numpy as np
import pandas as pd
import pytest

from conftest import ROOT
from ephys_analysis import anomaly_fix as af
from ephys_analysis.abf import clip_flags, clip_of, format_sweep_list, kept_sweeps, parse_sweep_list
from ephys_analysis.anomalies import cell_loss_flag, lost_from, loss_comment
from ephys_analysis.utils import load_config

CFG = load_config(ROOT / "02_ephys_anomaly-fix")
META = load_config(ROOT / "01_ephys_meta-org")
RNG = np.random.default_rng(1)


# --------------------------------------------------------------------------- clip helpers
@pytest.mark.parametrize("text,expected", [("1-2", [1, 2]), ("1; 3", [1, 3]), ("2", [2]), ("1-2; 5", [1, 2, 5]),
                                           ("3|1", [1, 3]), (" 1 - 3 ", [1, 2, 3])])
def test_parse_sweep_list(text, expected):
    assert parse_sweep_list(text) == expected


@pytest.mark.parametrize("text", ["", "0", "2-1", "a", "1,2", "1.5"])
def test_parse_sweep_list_refuses(text):
    with pytest.raises(ValueError):
        parse_sweep_list(text)


def test_format_and_clip_of():
    assert format_sweep_list([5, 1, 2, 3]) == "1-3;5"
    assert clip_of({}) == (None, None)
    assert clip_of({"keep_sweeps": "1-2", "keep_until_s": np.nan}) == ([0, 1], None)
    assert clip_of({"keep_sweeps": np.nan, "keep_until_s": "400"}) == (None, 400.0)
    assert clip_flags({"keep_until_s": 48.0}) == ["clipped_at=48s"]
    assert clip_flags({"keep_sweeps": "1;2"}) == ["sweeps_kept=1-2"]
    assert clip_flags({}) == []
    assert kept_sweeps(3, {}) == [0, 1, 2]
    assert kept_sweeps(3, {"keep_sweeps": "2-5"}) == [1, 2]


# --------------------------------------------------------------------------- detection (01)
def medians(*segments):
    """1 s window medians: (value, n_windows) segments plus a little noise."""
    return np.concatenate([np.full(n, v) + RNG.normal(0, 0.5, n) for v, n in segments])


def test_lost_from_near_zero():
    med = medians((-60, 100), (-3, 30))
    i, kind, before, after = lost_from(med, 1.0, -10, None, 20, 5)
    assert i == 100 and kind == "near_zero" and before == pytest.approx(-60, abs=1) and after == pytest.approx(-3, abs=1)


def test_lost_from_depolarised_needs_shrinking_spikes():
    med = medians((-45, 60), (-30, 40))
    shrinking = np.r_[np.full(60, 30.0), np.full(40, -20.0)]       # spike peaks: +30 mV before, none after
    full = np.r_[np.full(60, 30.0), np.full(40, 35.0)]             # full-size spikes continue
    assert lost_from(med, 1.0, -10, 10, 20, 5, shrinking)[:2] == (60, "depolarised")
    assert lost_from(med, 1.0, -10, 10, 20, 5, full)[0] is None     # e.g. a holding current switched off
    assert lost_from(med, 1.0, -10, None, 20, 5, shrinking)[0] is None   # depolarisation rule off (timecourse)


def test_lost_from_ignores_responses_that_recover_and_short_ends():
    assert lost_from(medians((-60, 50), (-2, 20), (-60, 50)), 1.0, -10, 10, 20, 5)[0] is None
    assert lost_from(medians((-60, 100), (-2, 3)), 1.0, -10, 10, 20, 5)[0] is None   # lost part < 5 s


def test_lost_from_near_zero_from_the_start():
    i, kind, _, after = lost_from(medians((-2, 12)), 1.0, -10, 10, 20, 5)
    assert i == 0 and kind == "near_zero" and after == pytest.approx(-2, abs=1)


def test_cell_loss_flag():
    loss = {"onset_s": 493.0, "sweep": 1, "kind": "near_zero", "before_mV": -69.0, "after_mV": -3.0, "keep_s": 488.0}
    flag, sev, detail, value = cell_loss_flag(loss, "Protocol Comments: 'Cell died'", 1)
    assert flag == "possible_cell_loss" and sev == "review" and value == 488
    assert "493 s" in detail and "Cell died" in detail
    _, _, detail, value = cell_loss_flag(None, "Protocol Comments: 'Lost cell'", 3)
    assert np.isnan(value) and detail.startswith("comment:")
    assert cell_loss_flag(None, "", 1) is None
    steps = {"onset_s": 55.0, "sweep": 3, "kind": "near_zero", "before_mV": -38.0, "after_mV": -3.0, "keep_n": 2}
    assert cell_loss_flag(steps, "", 3)[3] == 2 and "sweep 3" in cell_loss_flag(steps, "", 3)[2]


@pytest.mark.parametrize("text,hit", [("Lost cell during recording", True), ("Cell died while away", True),
                                      ("Seal is dead.", True), ("Easy seal and breaking.", False),
                                      ("close to the pipette", False), ("Good AP, stable", False)])
def test_loss_comment(text, hit):
    assert bool(loss_comment({"Protocol Comments": text}, META)) is hit


# --------------------------------------------------------------------------- decisions (02)
def recs():
    return pd.DataFrame({"recording_id": ["r_cont", "r_steps"], "abf_filename": ["r_cont.abf", "r_steps.abf"],
                         "abf_family": ["spontaneous", "current_steps"], "sweep_count": [1, 3],
                         "total_duration_s": [180.0, 90.0], "adc_kinds": ["voltage | voltage"] * 2,
                         "command_dac": ["1", "1"], "cell_tag": ["c1", "c1"], "label": ["", ""], "clamp_mode": ["", ""]})


def row(rid, flag, decision, value, allowed="keep_until_s, keep_sweeps, accept, exclude", note=""):
    return {**{c: "" for c in af.SHEET_COLUMNS}, "recording_id": rid, "abf_filename": rid + ".abf", "flag": flag,
            "allowed_actions": allowed, "decision": decision, "value": value, "note": note}


def test_clip_suggestion():
    assert af.clip_suggestion(48.0, {"sweep_count": 1}) == ("keep_until_s", "48")
    assert af.clip_suggestion(2.0, {"sweep_count": 3}) == ("keep_sweeps", "1-2")
    assert af.clip_suggestion(0.0, {"sweep_count": 1}) == ("exclude", "")
    assert af.clip_suggestion(np.nan, {"sweep_count": 3}) == ("keep_sweeps", "")


@pytest.mark.parametrize("rid,decision,value,ok", [
    ("r_cont", "keep_until_s", "48", True), ("r_cont", "keep_until_s", "200", False),
    ("r_cont", "keep_until_s", "-3", False), ("r_cont", "keep_sweeps", "1", False),
    ("r_steps", "keep_sweeps", "1-2", True), ("r_steps", "keep_sweeps", "1-4", False),
    ("r_steps", "keep_sweeps", "1-3", False), ("r_steps", "keep_until_s", "30", False),
    ("r_steps", "keep_sweeps", "", False)])
def test_validate_clips(rid, decision, value, ok):
    st = af.validate_decisions(pd.DataFrame([row(rid, "possible_cell_loss", decision, value)]), CFG, recs())
    assert (st["decision_status"].iloc[0] == "ok") is ok


def test_manual_row_is_filled_in_and_applied():
    sheet = pd.DataFrame([{**row("", "manual", "keep_sweeps", "1-2", allowed=""), "abf_filename": "r_steps"}])
    sheet, done, left = af.rekey_decisions(sheet, recs())
    assert sheet.loc[0, "recording_id"] == "r_steps" and sheet.loc[0, "abf_filename"] == "r_steps.abf"
    assert not done and not left                     # filling in a new row is not a re-key
    sheet = af.complete_manual_rows(sheet, recs(), CFG)
    assert sheet.loc[0, "severity"] == "review" and "keep_sweeps" in sheet.loc[0, "allowed_actions"]
    assert sheet.loc[0, "protocol"] == "current_steps"
    no_flags = pd.DataFrame(columns=["recording_id", "abf_filename", "flag", "severity", "detail", "value"])
    auto = af.auto_resolve(recs(), no_flags, CFG)
    status, issues = af.resolve(recs(), no_flags, auto, af.validate_decisions(sheet, CFG, recs()))
    st = status.set_index("recording_id")
    assert st.loc["r_steps", "state"] == "ready" and st.loc["r_steps", "keep_sweeps"] == "1-2"
    assert "manual" in set(issues["flag"])


def test_undecided_manual_row_keeps_the_recording_pending():
    sheet = pd.DataFrame([row("r_cont", "manual", "", "")])
    no_flags = pd.DataFrame(columns=["recording_id", "abf_filename", "flag", "severity", "detail", "value"])
    status, _ = af.resolve(recs(), no_flags, af.auto_resolve(recs(), no_flags, CFG),
                           af.validate_decisions(sheet, CFG, recs()))
    assert status.set_index("recording_id").loc["r_cont", "state"] == "pending"


def test_conflicting_decisions_are_invalid():
    f = pd.DataFrame([{"recording_id": "r_cont", "abf_filename": "r_cont.abf", "flag": fl, "severity": "review",
                       "detail": "d", "value": np.nan} for fl in ("protocol_mismatch", "telegraph_mode_mismatch")])
    sheet = pd.DataFrame([row("r_cont", "protocol_mismatch", "relabel", "spontaneous", "relabel, accept, exclude"),
                          row("r_cont", "telegraph_mode_mismatch", "relabel", "ramp", "accept, relabel, exclude")])
    status, issues = af.resolve(recs(), f, af.auto_resolve(recs(), f, CFG), af.validate_decisions(sheet, CFG, recs()))
    assert status.set_index("recording_id").loc["r_cont", "state"] == "pending"
    assert (issues["resolution"] == "invalid").sum() == 2
    assert "conflicting relabel" in issues["how"].iloc[0]


def test_corrections_carry_the_clip():
    r = recs().iloc[0]
    c = af.corrections_for(r, {"keep_until_s": "48"})
    assert c["keep_until_s"] == 48.0 and c["keep_sweeps"] == ""
    c = af.corrections_for(recs().iloc[1], {"keep_sweeps": "2; 1"})
    assert c["keep_sweeps"] == "1-2" and np.isnan(c["keep_until_s"])
