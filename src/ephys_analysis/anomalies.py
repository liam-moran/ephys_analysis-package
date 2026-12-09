"""Recording flags: technical QC and acquisition anomalies that must be fixed before analysis.

Everything here only FLAGS. Nothing is changed or removed; fixing belongs to
``02_ephys_anomaly-fix``.

Flag table (long format), one row per recording x flag:
    recording_id | abf_filename | flag | severity | detail | value

``value`` holds the key number behind a flag where there is one (e.g. the median
voltage for a gain error, the bias current parsed from a recording-book comment),
so that 02_ephys_anomaly-fix can act on it without re-parsing text.

Severity:
    needs_fix  acquisition problem that must be corrected before analysis
    review     a person must decide (classification, matching, metadata)
    info       noted, no action required
"""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from .abf import first_adc_of_kind, open_abf, standard_scale, unit_kind

FLAG_COLUMNS = ["recording_id", "abf_filename", "flag", "severity", "detail", "value"]


def _flag(rows, rec, flag, severity, detail="", value=np.nan):
    rows.append({"recording_id": rec.get("recording_id", ""), "abf_filename": rec.get("abf_filename", ""),
                 "flag": flag, "severity": severity, "detail": detail, "value": value})


# --------------------------------------------------------------------------- signal checks
def signal_flags(signals: list[np.ndarray], kinds: list[str], names: list[str], cfg: dict) -> list[tuple]:
    """Check recorded signals (standard units: mV / pA), one array per ADC.

    Returns (flag, severity, detail, value) tuples for:

    * ``duplicated_voltage_no_current``: current-clamp file with no current-unit
      channel, where two voltage channels carry the same signal (|r| >= threshold).
      The injected current was therefore not recorded.
    * ``possible_gain_error``: the primary voltage channel lies outside the
      physiological range (e.g. ~20x scaling). An approximate factor is reported.
    """
    a = cfg["anomalies"]
    out = []
    voltage_ch = [i for i, k in enumerate(kinds) if k == "voltage"]
    current_clamp = bool(kinds) and kinds[0] == "voltage"
    if not current_clamp:
        return out

    if "current" not in kinds and len(voltage_ch) >= 2:
        v0 = signals[voltage_ch[0]]
        for j in voltage_ch[1:]:
            vj = signals[j]
            if v0.std() > 0 and vj.std() > 0:
                r = float(np.corrcoef(v0, vj)[0, 1])
                if abs(r) >= a["duplicate_min_correlation"]:
                    slope, offset = np.polyfit(v0, vj, 1)
                    out.append(("duplicated_voltage_no_current", "needs_fix",
                                f"ADC{voltage_ch[0]} '{names[voltage_ch[0]]}' and ADC{j} '{names[j]}' "
                                f"both carry voltage (r={r:.3f}, slope={slope:.2f}, offset={offset:.1f} mV); "
                                f"no current channel recorded", r))

    v = signals[voltage_ch[0]]
    med = float(np.median(v))
    p1, p99 = np.percentile(v, [1, 99])
    lo, hi = a["voltage_median_range_mV"]
    if not (lo <= med <= hi) or (p99 - p1) > a["voltage_max_span_mV"]:
        factor = med / a["typical_rmp_mV"]
        out.append(("possible_gain_error", "needs_fix",
                    f"ADC{voltage_ch[0]} median {med:.1f} mV (1-99 %: {p1:.1f} to {p99:.1f} mV), "
                    f"expected median {lo} to {hi} mV; roughly {factor:.1f}x a typical RMP", med))
    return out


def channel_signal_checks(abf_path, cfg: dict, max_samples: int = 2_000_000, clamp_mode: str = "",
                          family: str = "", loss_comment: str = "") -> list[tuple]:
    """Load the first sweep of every ADC (up to ``max_samples``) and run ``signal_flags``.
    In current clamp, also look for a lost cell in the voltage (``cell_loss_signal``); a lost
    cell (voltage and/or ``loss_comment`` from the recording book) gives ``possible_cell_loss``."""
    abf = open_abf(abf_path)
    signals = []
    for ch in range(abf.channelCount):
        abf.setSweep(0, channel=ch)
        scale, _ = standard_scale(abf.adcUnits[ch])
        signals.append(np.asarray(abf.sweepY[:max_samples], dtype=float) * scale)
    out = signal_flags(signals, [unit_kind(u) for u in abf.adcUnits], list(abf.adcNames), cfg)
    del signals
    loss = cell_loss_signal(abf, family, cfg) if clamp_mode == "current_clamp" else None
    flag = cell_loss_flag(loss, loss_comment, abf.sweepCount)
    return out + ([flag] if flag else [])


# --------------------------------------------------------------------------- lost cell
CELL_LOSS_DEFAULTS = {"window_s": 1.0, "near_zero_mV": -10.0, "depolarisation_mV": 10.0, "reference_s": 20.0,
                      "min_lost_s": 5.0, "margin_s": 5.0, "spike_drop_mV": 10.0,
                      "depolarisation_families": ["spontaneous", "current_steps", "ramp"]}


def window_medians(abf, adc: int, window_s: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Median and maximum of the voltage (mV) in consecutive ``window_s`` windows of every sweep,
    joined end to end. Returns (median_mV, max_mV, sweep index, time of the window start in s
    from the start of the joined recording). Medians ignore spikes; maxima are the spike peaks.
    float32 keeps memory low."""
    scale, _ = standard_scale(abf.adcUnits[adc])
    fs = float(abf.dataRate)
    w = max(1, int(round(window_s * fs)))
    meds, peaks, sweeps, times, offset = [], [], [], [], 0.0
    for s in range(abf.sweepCount):
        abf.setSweep(s, channel=adc)
        y = np.asarray(abf.sweepY, dtype=np.float32)
        n = y.size // w
        m = np.median(y[:n * w].reshape(n, w), axis=1) * scale if n else np.array([np.median(y) * scale])
        p = y[:n * w].reshape(n, w).max(axis=1) * scale if n else np.array([y.max() * scale])
        meds.append(m.astype(float))
        peaks.append(p.astype(float))
        sweeps.append(np.full(m.size, s))
        times.append(offset + np.arange(m.size) * w / fs)
        offset += y.size / fs
    return np.concatenate(meds), np.concatenate(peaks), np.concatenate(sweeps), np.concatenate(times)


def lost_from(med: np.ndarray, window_s: float, near_zero_mV: float, depolarisation_mV: float | None,
              reference_s: float, min_lost_s: float, peaks: np.ndarray | None = None,
              spike_drop_mV: float = 10.0) -> tuple[int | None, str, float, float]:
    """First window from which the cell stays lost until the end of the recording.

    * ``near_zero``: every window median from here to the end is above ``near_zero_mV`` (the
      electrode reads the bath or the seal is gone).
    * ``depolarised`` (only when ``depolarisation_mV`` is given): every window median from here to
      the end is at least ``depolarisation_mV`` above the median of the ``reference_s`` before it,
      AND (with ``peaks``, the window maxima) the spikes after it are no longer full-size: their
      highest peak (from 2 s after the onset) is ``spike_drop_mV`` below the highest peak before,
      or below 0 mV. A cell that
      depolarises and keeps firing full action potentials (e.g. a holding current switched off)
      is not flagged.
    Both need at least ``min_lost_s`` until the end. A response that recovers is never flagged.
    Returns (window index or None, kind, median before, median after).
    """
    n = med.size
    need = int(np.ceil(min_lost_s / window_s))
    if n < need + 1:
        return None, "", np.nan, np.nan
    suffix_min = np.minimum.accumulate(med[::-1])[::-1]
    if suffix_min[0] > near_zero_mV:                  # near 0 mV from the start: no cell recorded
        return 0, "near_zero", np.nan, float(np.median(med))
    ref_n = max(1, int(round(reference_s / window_s)))
    for i in range(1, n - need + 1):
        before = float(np.median(med[max(0, i - ref_n):i]))
        if suffix_min[i] > near_zero_mV and before <= near_zero_mV:
            return i, "near_zero", before, float(np.median(med[i:]))
        if depolarisation_mV is not None and suffix_min[i] - before >= depolarisation_mV:
            if peaks is not None:
                skip = min(n - 1, i + max(1, int(round(2.0 / window_s))))   # the jump itself may hold a last spike
                peak_before, peak_after = float(peaks[:i].max()), float(peaks[skip:].max())
                if peak_after >= 0 and peak_after > peak_before - spike_drop_mV:
                    continue                          # still full-size spikes: not a lost cell
            return i, "depolarised", before, float(np.median(med[i:]))
    return None, "", np.nan, np.nan


def cell_loss_signal(abf, family: str, cfg: dict) -> dict | None:
    """Look for a lost cell in a current-clamp recording (``lost_from`` on 1 s window medians of
    the voltage). Returns None, or a dict with the onset (s, sweep), the kind, the median voltage
    before and after, and the suggested clip: ``keep_s`` (single sweep: onset - margin, whole
    seconds) or ``keep_n`` (episodic: the sweeps before the one in which the cell was lost)."""
    c = {**CELL_LOSS_DEFAULTS, **(cfg.get("anomalies", {}).get("cell_loss") or {})}
    adc = first_adc_of_kind(abf, "voltage")
    if adc is None:
        return None
    med, peak, sweep, start = window_medians(abf, adc, c["window_s"])
    depol = c["depolarisation_mV"] if family in c["depolarisation_families"] else None
    i, kind, before, after = lost_from(med, c["window_s"], c["near_zero_mV"], depol, c["reference_s"], c["min_lost_s"],
                                       peak, c["spike_drop_mV"])
    if i is None:
        return None
    onset = float(start[i])
    out = {"onset_s": onset, "sweep": int(sweep[i]) + 1, "kind": kind, "before_mV": before, "after_mV": after}
    if abf.sweepCount > 1:
        out["keep_n"] = int(sweep[i])                 # sweeps 1..keep_n are complete before the loss
    else:
        out["keep_s"] = float(max(0.0, np.floor(onset - c["margin_s"])))
    return out


def cell_loss_flag(loss: dict | None, comment: str, sweep_count: int) -> tuple | None:
    """The ``possible_cell_loss`` flag (review) from the voltage evidence and/or a recording-book
    comment. Its value is the suggested clip: seconds to keep (single sweep) or the number of
    sweeps to keep (episodic); 0 = lost from the start; NaN = comment only (no suggestion)."""
    if loss is None and not comment:
        return None
    parts, value = [], np.nan
    if loss is not None:
        what = ("stays near 0 mV" if loss["kind"] == "near_zero"
                else "stays depolarised and the spikes shrink or stop")
        where = f"{loss['onset_s']:.0f} s" + (f" (sweep {loss['sweep']})" if sweep_count > 1 else "")
        if loss["onset_s"] == 0 and loss["kind"] == "near_zero":
            parts.append(f"voltage: near 0 mV for the whole recording (median {loss['after_mV']:.0f} mV)")
        else:
            parts.append(f"voltage: from {where} the membrane potential {what} to the end "
                         f"(median {loss['before_mV']:.0f} mV before, {loss['after_mV']:.0f} mV after)")
        value = float(loss.get("keep_n", loss.get("keep_s", np.nan)))
    if comment:
        parts.append(f"comment: {comment}")
    return ("possible_cell_loss", "review", "; ".join(parts), value)


# --------------------------------------------------------------------------- header checks
def _json_list(value) -> list:
    try:
        return list(json.loads(value)) if isinstance(value, str) and value else []
    except (ValueError, TypeError):
        return []


def header_flags(rec: dict, clamp_mode: str, family: str, command_dacs: list[int], cfg: dict) -> list[tuple]:
    """Compare amplifier/Clampex header settings with what the protocol should look like.

    * ``telegraph_off``: Clampex did not receive gains/mode from the amplifier.
    * ``telegraph_mode_mismatch``: amplifier mode disagrees with the mode inferred from units.
    * ``unexpected_command_sensitivity``: command DAC scale differs from the expected
      MultiClamp setting (current clamp pA/V, voltage clamp mV/V).
    * ``baseline_not_zero_current``: a baseline protocol (no current manipulation) whose
      Clampex holding level or command is not 0 pA.
    """
    e = cfg["expected"]
    out = []
    p = cfg["classification"].get("primary_adc_index", 0)
    enabled = _json_list(rec.get("telegraph_enabled"))
    modes = _json_list(rec.get("telegraph_mode"))
    scales = _json_list(rec.get("dac_scale_factor"))
    holding = _json_list(rec.get("dac_holding_level"))
    dac_kinds = str(rec.get("dac_kinds", "")).split(" | ")

    if enabled and p < len(enabled):
        if not enabled[p]:
            out.append(("telegraph_off", "review",
                        "amplifier telegraph disabled: gains and clamp mode were not confirmed by the amplifier", np.nan))
        elif modes and p < len(modes):
            tel_mode = e["telegraph_modes"].get(int(modes[p]), "unknown")
            if clamp_mode in ("voltage_clamp", "current_clamp") and tel_mode != clamp_mode:
                out.append(("telegraph_mode_mismatch", "review",
                            f"amplifier reported {tel_mode} (mode {int(modes[p])}), channel units indicate {clamp_mode}",
                            modes[p]))

    for d in command_dacs:
        if d >= len(scales) or d >= len(dac_kinds):
            continue
        kind = dac_kinds[d]
        expected = {"current": e["cc_command_sensitivity_pA_per_V"],
                    "voltage": e["vc_command_sensitivity_mV_per_V"]}.get(kind)
        if expected is not None and abs(scales[d] - expected) > 1e-6 * max(1.0, expected):
            unit = "pA/V" if kind == "current" else "mV/V"
            out.append(("unexpected_command_sensitivity", "review",
                        f"DAC{d} command sensitivity {scales[d]:g} {unit}, expected {expected:g} {unit} "
                        f"({e['amplifier']})", scales[d]))

    if family in e["baseline_families"]:
        try:
            dacs = json.loads(rec.get("dac_summary_json") or "{}")
        except (ValueError, TypeError):
            dacs = {}
        tol = cfg["classification"]["rules"]["flat_command_tolerance"]["current_pA"]
        for key, s in (dacs.items() if isinstance(dacs, dict) else []):
            d = int(key)
            if s.get("kind") != "current" or "error" in s:
                continue
            hold = holding[d] if d < len(holding) else 0.0
            lo, hi = min(s.get("per_sweep_min", [0])), max(s.get("per_sweep_max", [0]))
            if abs(hold) > tol or abs(lo) > tol or abs(hi) > tol:
                out.append(("baseline_not_zero_current", "needs_fix",
                            f"baseline protocol should inject 0 pA; DAC{d} holding {hold:g} pA, "
                            f"command range {lo:g} to {hi:g} pA", hold if abs(hold) > tol else lo))
    return out


# --------------------------------------------------------------------------- recording-book checks
def parse_current_comment(text, patterns: dict) -> tuple[bool, float]:
    """Does a recording-book comment mention injected/holding/bias current?

    Returns (mentioned, value_pA). ``value_pA`` is the first number followed by pA
    (e.g. "-10pA holding" -> -10.0), or NaN when only a keyword was found.
    """
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return False, np.nan
    s = str(text)
    m = re.search(patterns["value_regex"], s, flags=re.IGNORECASE)
    if m:
        return True, float(m.group(1).replace(" ", ""))
    if any(k in s.lower() for k in patterns["keywords"]):
        return True, np.nan
    return False, np.nan


def book_flags(rec: dict, clamp_mode: str, cfg: dict) -> list[tuple]:
    """Compare recording-book entries with the ABF.

    * ``book_mentions_current``: in current clamp, a comment mentions injected / holding /
      bias current that the ABF cannot show (amplifier-set bias is not recorded).
    * ``book_date_mismatch``: 'Date Recorded' differs from the ABF recording date.
    """
    e = cfg["expected"]
    out = []
    if clamp_mode == "current_clamp":
        for col in e["book_comment_columns"]:
            mentioned, value = parse_current_comment(rec.get(col), e["current_comment"])
            if mentioned:
                out.append(("book_mentions_current", "review",
                            f"{col}: '{rec.get(col)}' (current not visible in the ABF)", value))
                break
    from .metadata import book_columns
    book_date, abf_date = rec.get(book_columns(cfg)["date"]), rec.get("recording_start")
    if isinstance(book_date, str) or not pd.isna(book_date):
        try:
            b = pd.to_datetime(book_date).date()
            a = pd.to_datetime(abf_date).date()
            if b != a:
                out.append(("book_date_mismatch", "review", f"book {b}, ABF {a}", np.nan))
        except (ValueError, TypeError):
            pass
    return out


def loss_comment(rec: dict, cfg: dict) -> str:
    """The recording-book comment that says the cell was lost or died (keywords in
    ``expected.cell_loss_comment.keywords``), as "<column>: '<text>'", or ''."""
    e = cfg["expected"]
    words = (e.get("cell_loss_comment") or {}).get("keywords") or []
    if not words:
        return ""
    pattern = re.compile(r"\b(" + "|".join(words) + r")\b", flags=re.IGNORECASE)
    for col in e["book_comment_columns"]:
        text = rec.get(col)
        if isinstance(text, str) and pattern.search(text):
            return f"{col}: '{text.strip()}'"
    return ""


def book_quality(rec: dict, cfg: dict) -> str:
    """The recording-book quality rating of a recording: 'remove', 'unsure', 'good' or '' (not
    rated, unknown value, or no quality column). Column: ``recording_book.columns.quality``;
    values: ``recording_book.quality_values`` (case and surrounding spaces ignored)."""
    b = cfg.get("recording_book") or {}
    col = (b.get("columns") or {}).get("quality")
    value = _text(rec.get(col)).lower() if col else ""
    for rating, words in (b.get("quality_values") or {}).items():
        if value and value in [str(w).strip().lower() for w in words]:
            return str(rating)
    return ""


def quality_detail(rec: dict, cfg: dict) -> str:
    """'<quality column> = <value>' plus the recording-book comments, for the quality flags."""
    col = cfg["recording_book"]["columns"]["quality"]
    parts = [f"{col} = {_text(rec.get(col))}"]
    for c in cfg["expected"].get("book_comment_columns", []):
        if _text(rec.get(c)):
            parts.append(f"{c}: '{_text(rec.get(c))}'")
    return "; ".join(parts)


# --------------------------------------------------------------------------- full flag table
def _text(value) -> str:
    """Non-empty text, or '' for None / NaN / blank."""
    return "" if value is None or (isinstance(value, float) and np.isnan(value)) else str(value).strip()


def build_flags(recordings: pd.DataFrame, classification: pd.DataFrame, book_issues: pd.DataFrame,
                unmatched_book: pd.DataFrame, cfg: dict, log=print) -> pd.DataFrame:
    """Combine all flags for the meta-org project into one long table."""
    rows: list[dict] = []
    cls = classification.set_index("recording_id")
    for _, r in recordings.iterrows():
        rec = r.to_dict()
        if rec.get("read_status") != "ok":
            _flag(rows, rec, "unreadable_file", "needs_fix", str(rec.get("read_error")))
            continue
        quality = book_quality(rec, cfg) if rec.get("match_status") == "matched" else ""
        if quality == "remove":         # rated Remove in the book: catalogued only, nothing else is done
            _flag(rows, rec, "book_quality_remove", "review",
                  quality_detail(rec, cfg) + " (excluded automatically in 02; the file is kept, not analysed)")
            continue
        if quality == "unsure":
            _flag(rows, rec, "book_quality_unsure", "review", quality_detail(rec, cfg))
        if "unknown" in str(rec.get("adc_kinds", "")).split(" | "):
            _flag(rows, rec, "unknown_channel_units", "review", str(rec.get("adc_units")))
        sr = float(rec.get("sample_rate_Hz") or 0)
        if sr < cfg["anomalies"]["min_sample_rate_Hz"]:
            _flag(rows, rec, "low_sample_rate", "review", f"{sr:g} Hz")
        if rec.get("match_status") != "matched":
            _flag(rows, rec, f"book_{rec.get('match_status')}", "review", str(rec.get("match_note") or ""))
        elif _text(rec.get("book_name_normalised")):
            _flag(rows, rec, "book_name_normalised", "info",
                  f"file {rec.get('recording_stem')}, book {rec.get('book_name_normalised')}")
        if _text(rec.get("duplicate_copies")):
            _flag(rows, rec, "duplicate_file_copy", "info",
                  f"identical copies counted once: {rec.get('duplicate_copies')}")
        if rec.get("cell_tag_source") != "recording_book":
            _flag(rows, rec, "missing_cell_tag", "review",
                  f"filename candidate: {rec.get('cell_tag_candidate_from_filename')}")
        c = cls.loc[rec["recording_id"]]
        if c["classification_status"] in ("ambiguous", "mismatch", "unsupported"):
            _flag(rows, rec, f"protocol_{c['classification_status']}", "review", str(c["review_reason"]))
        elif c["review_reason"] and c["classification_status"] == "confirmed":
            _flag(rows, rec, "protocol_note", "info", str(c["review_reason"]))
        dacs = [int(d) for d in str(c["command_dac"]).split(",") if str(d).strip().isdigit()]
        checks = header_flags(rec, c["clamp_mode"], c["abf_family"], dacs, cfg) + book_flags(rec, c["clamp_mode"], cfg)
        comment = loss_comment(rec, cfg)
        try:
            checks += channel_signal_checks(rec["original_path"], cfg, clamp_mode=c["clamp_mode"],
                                            family=c["abf_family"], loss_comment=comment)
        except Exception as exc:
            checks.append(("signal_check_failed", "review", repr(exc), np.nan))
            if comment:
                checks.append(cell_loss_flag(None, comment, int(rec.get("sweep_count") or 1)))
        for flag, sev, detail, value in checks:
            _flag(rows, rec, flag, sev, detail, value)

    for _, i in book_issues.iterrows():
        _flag(rows, {}, "recording_book_" + str(i["issue"]), "review",
              f"sheet {i['sheet']}, row {i['row']}, column {i['column']}: {i['value']}")
    if cfg.get("_book_others"):
        _flag(rows, {}, "other_recording_books", "info",
              f"used {cfg['paths'].get('recording_book_used')} (newest); not used: {', '.join(cfg['_book_others'])}")
    if len(unmatched_book):
        names = ", ".join(map(str, unmatched_book.iloc[:, 0].head(5)))
        _flag(rows, {}, "book_rows_without_abf", "info",
              f"{len(unmatched_book)} Recording Log rows have no ABF in abf_root (e.g. {names})")
    return pd.DataFrame(rows, columns=FLAG_COLUMNS)


def recording_status(flags: pd.DataFrame, recording_ids: pd.Series) -> pd.Series:
    """Per recording: 'needs_fix' > 'review' > 'ok' (worst flag wins)."""
    rank = {"ok": 0, "review": 1, "needs_fix": 2}
    worst: dict[str, str] = {}
    for rid, sev in zip(flags["recording_id"], flags["severity"]):
        if rid and sev in rank and rank[sev] > rank[worst.get(rid, "ok")]:
            worst[rid] = sev
    return recording_ids.map(lambda rid: worst.get(rid, "ok"))


def flag_summary(flags: pd.DataFrame, recording_ids: pd.Series) -> pd.Series:
    g = flags[flags["recording_id"] != ""].groupby("recording_id")["flag"].apply(lambda s: "; ".join(s))
    return recording_ids.map(g).fillna("")

