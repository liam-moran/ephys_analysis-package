"""02_ephys_anomaly-fix steps: auto-resolve -> decision sheet -> apply -> organise -> report.

Inputs are the outputs of 01_ephys_meta-org (recordings.csv, flags.csv).

* Known acquisition problems are resolved automatically and logged:
  ``duplicated_voltage_no_current`` and ``possible_gain_error``.
* Every other review / needs_fix flag needs a decision in ``decisions.xlsx``.
* Rows you add yourself with flag ``manual`` (e.g. to clip a recording in which the cell was
  lost) are decided like any other row.
* A recording is **ready** when all its flags are resolved, **excluded** when any
  decision is ``exclude``, otherwise **pending**. Only ready recordings are copied
  into ``output/protocol_sorted/``. Originals are never changed; corrections are
  recorded in ``analysis_ready.csv`` for the protocol analyses to apply.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from .abf import format_sweep_list, parse_sweep_list
from .classification import copy_sorted
from .utils import clear_output, load_config, repo_path

PROJECT = "02_ephys_anomaly-fix"
ACTIONABLE = ("review", "needs_fix")
SHEET_COLUMNS = ["recording_id", "abf_filename", "cell_tag", "protocol", "flag", "severity", "detail",
                 "suggested_action", "suggested_value", "allowed_actions",
                 "decision", "value", "note", "decided_by", "decided_on"]
VALUE_REQUIRED = {"relabel", "bias_current", "rescale", "notch", "keep_sweeps", "keep_until_s"}
MANUAL_FLAG = "manual"           # rows the user adds to the sheet (no flag from 01)
NOISE_DEFAULTS = {"mains_Hz": 50.0, "mains_harmonics": 5, "mains_window_s": 1.0, "notch_Q": 30.0}


# --------------------------------------------------------------------------- setup / load
def setup(repo_root: Path | str, fresh: bool = False) -> tuple[dict, dict, Path]:
    """Load this project's config and the 01 config. ``fresh`` clears ``output/``
    (never the decision sheet, which lives outside ``output/``)."""
    cfg = load_config(Path(repo_root) / PROJECT)
    meta_cfg = load_config(Path(repo_root) / cfg["inputs"]["meta_org_project"])
    out = cfg["_project_dir"] / "output"
    if fresh:
        clear_output(out)
    out.mkdir(parents=True, exist_ok=True)
    return cfg, meta_cfg, out


def load_inputs(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read recordings.csv and flags.csv from 01."""
    rec_path, flag_path = repo_path(cfg, cfg["inputs"]["recordings"]), repo_path(cfg, cfg["inputs"]["flags"])
    for p in (rec_path, flag_path):
        if not p.exists():
            raise FileNotFoundError(f"{p} not found: run 01_ephys_meta-org first.")
    recordings = pd.read_csv(rec_path, dtype={"cell_tag": "string", "command_dac": "string"})
    flags = pd.read_csv(flag_path, dtype={"recording_id": "string"})
    flags["recording_id"] = flags["recording_id"].fillna("")
    flags["abf_filename"] = flags["abf_filename"].fillna("")
    flags["detail"] = flags["detail"].fillna("")
    return recordings, flags


# --------------------------------------------------------------------------- step 1: auto-resolve
def choose_gain(median_mV: float, rules: dict) -> tuple[float | None, str]:
    """Standard gain that brings ``median_mV`` closest to a typical RMP.

    Returns (factor, explanation); factor is None when no gain is clearly best.
    """
    lo, hi = rules["plausible_rmp_mV"]
    typical = rules["typical_rmp_mV"]
    if lo <= median_mV <= hi:
        return None, f"median {median_mV:.0f} mV is already plausible; no rescaling"
    cands = sorted((abs(median_mV / g - typical), g) for g in rules["standard_gains"] if lo <= median_mV / g <= hi)
    if not cands:
        return None, f"no standard gain brings median {median_mV:.0f} mV into {lo} to {hi} mV"
    if len(cands) > 1 and cands[1][0] - cands[0][0] < rules["min_margin_mV"]:
        return None, (f"gains {cands[0][1]:g} and {cands[1][1]:g} are both plausible "
                      f"(corrected medians {median_mV / cands[0][1]:.0f} and {median_mV / cands[1][1]:.0f} mV)")
    g = cands[0][1]
    return g, f"median {median_mV:.0f} mV / {g:g} = {median_mV / g:.1f} mV"


def auto_resolve(recordings: pd.DataFrame, flags: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Resolve duplicated-voltage and gain flags where the rules allow it, and exclude the
    recordings rated Remove in the recording book (``book_quality_remove``).

    Returns one row per resolved flag: recording_id, flag, action, value, how.
    """
    rules = cfg["auto_resolve"]
    fam = dict(zip(recordings["recording_id"], recordings["abf_family"].fillna("")))
    rec_flags = flags.groupby("recording_id")["flag"].apply(set).to_dict()
    rows = []
    for _, f in flags[flags["recording_id"] != ""].iterrows():
        rid, family = f["recording_id"], fam.get(f["recording_id"], "")
        if f["flag"] == "duplicated_voltage_no_current":
            d = rules["duplicated_voltage_no_current"]
            others = rec_flags.get(rid, set())
            if family in d["voltage_only_families"]:
                rows.append((rid, f["flag"], "voltage_only", np.nan,
                             f"{family}: 0 pA protocol, no current needed; voltage = primary ADC"))
            elif family in d["command_as_current_families"] and not others & {"unexpected_command_sensitivity", "telegraph_off"}:
                rows.append((rid, f["flag"], "command_as_current", np.nan,
                             f"{family}: current = command waveform (telegraphed sensitivity as expected); "
                             f"command, not measured"))
        elif f["flag"] == "book_quality_remove":
            rows.append((rid, f["flag"], "exclude", np.nan,
                         "rated Remove in the recording book: not analysed, not copied; the file stays in data/"))
        elif f["flag"] == "possible_gain_error" and pd.notna(f.get("value")):
            g, how = choose_gain(float(f["value"]), rules["possible_gain_error"])
            if g is not None:
                rows.append((rid, f["flag"], "rescale", g, how))
    return pd.DataFrame(rows, columns=["recording_id", "flag", "action", "value", "how"])


# --------------------------------------------------------------------------- step 2: decision sheet
def pending_flags(flags: pd.DataFrame, auto: pd.DataFrame) -> pd.DataFrame:
    """Recording-level review/needs_fix flags that were not auto-resolved. Recordings excluded
    automatically (rated Remove in the book) get no rows: nothing is decided for them."""
    keys = set(zip(auto["recording_id"], auto["flag"]))
    gone = set(auto.loc[auto["action"] == "exclude", "recording_id"])
    f = flags[(flags["recording_id"] != "") & flags["severity"].isin(ACTIONABLE) & ~flags["recording_id"].isin(gone)]
    return f[[(r, fl) not in keys for r, fl in zip(f["recording_id"], f["flag"])]]


def read_decision_sheet(path: Path) -> pd.DataFrame:
    if not Path(path).exists():
        return pd.DataFrame(columns=SHEET_COLUMNS)
    sheet = pd.read_excel(path, dtype=str).fillna("")
    for c in SHEET_COLUMNS:
        if c not in sheet.columns:
            sheet[c] = ""
    return sheet[SHEET_COLUMNS]


def rekey_decisions(sheet: pd.DataFrame, recordings: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Carry decisions over when ``recording_id``s changed (e.g. from the old path-based ids to
    content-based ids). A row whose id is no longer among the recordings gets the id of the
    recording with the same ``abf_filename``, if exactly one recording has that name. Only the
    ``recording_id`` column changes. Returns (sheet, re-keyed notes, rows that could not be re-keyed)."""
    sheet = sheet.copy()
    ids = set(recordings["recording_id"])
    by_name = recordings.groupby("abf_filename")["recording_id"].apply(list).to_dict()
    done, left = [], []
    for i, r in sheet.iterrows():
        if r["recording_id"] in ids or not (r["recording_id"] or r["abf_filename"]):
            continue
        name = str(r["abf_filename"]).strip()
        if name and not name.lower().endswith(".abf"):
            name += ".abf"                         # a manual row may give the name without .abf
        cands = by_name.get(name, [])
        if len(cands) == 1:
            if not r["recording_id"]:
                sheet.at[i, "abf_filename"] = name
                sheet.at[i, "recording_id"] = cands[0]
                continue                           # filling in a new manual row is not a re-key
            done.append(f"{r['recording_id']} -> {cands[0]} ({r['flag']})")
            sheet.at[i, "recording_id"] = cands[0]
        else:
            left.append(f"{r['recording_id']} ({r['abf_filename']}, {r['flag']}): "
                        f"{'no recording with this file name' if not cands else f'{len(cands)} recordings share this name'}")
    return sheet, done, left


def update_decision_sheet(pending: pd.DataFrame, recordings: pd.DataFrame, cfg: dict,
                          log=print) -> tuple[pd.DataFrame, int]:
    """Append a row for every pending flag that is not yet on the sheet. Rows already on the
    sheet are never changed, except that rows whose ``recording_id`` no longer exists are re-keyed
    by file name (``rekey_decisions``; a backup of the sheet is written first). Writes the sheet
    (Excel, with dropdowns) and returns (sheet, n_added)."""
    path = repo_path(cfg, cfg["decision_sheet"])
    sheet = read_decision_sheet(path)
    sheet, rekeyed, left = rekey_decisions(sheet, recordings)
    if rekeyed:
        backup = path.with_name(f"{path.stem}_backup_{date.today().isoformat()}{path.suffix}")
        if not backup.exists():
            shutil.copy2(path, backup)
        log(f"decision sheet: {len(rekeyed)} rows re-keyed to new recording_ids (backup: {backup.name})")
        for line in rekeyed:
            log(f"  re-keyed {line}")
    for line in left:
        log(f"decision sheet: WARNING, decision no longer matches a recording: {line}")
    have = set(zip(sheet["recording_id"], sheet["flag"]))
    info = recordings.set_index("recording_id")
    new = []
    for _, f in pending.iterrows():
        if (f["recording_id"], f["flag"]) in have:
            continue
        a = cfg["actions"].get(f["flag"], {"suggest": "accept", "allowed": ["accept", "exclude"]})
        r = info.loc[f["recording_id"]] if f["recording_id"] in info.index else {}
        txt = lambda key: "" if pd.isna(r.get(key, "")) else str(r.get(key, ""))   # empty Cell Tag etc.
        suggested_value = ""
        suggest = a["suggest"]
        if suggest == "relabel":
            suggested_value = txt("abf_family")
        elif suggest in ("bias_current", "rescale") and pd.notna(f.get("value")):
            suggested_value = f"{float(f['value']):g}"
        elif f["flag"] == "possible_cell_loss":
            suggest, suggested_value = clip_suggestion(f.get("value"), r)
        new.append({"recording_id": f["recording_id"], "abf_filename": f["abf_filename"],
                    "cell_tag": txt("cell_tag"), "protocol": txt("abf_family"),
                    "flag": f["flag"], "severity": f["severity"], "detail": f["detail"],
                    "suggested_action": suggest, "suggested_value": suggested_value,
                    "allowed_actions": ", ".join(a["allowed"]),
                    "decision": "", "value": "", "note": "", "decided_by": "", "decided_on": ""})
    if new:
        sheet = pd.concat([sheet, pd.DataFrame(new, columns=SHEET_COLUMNS)], ignore_index=True)
    sheet = complete_manual_rows(sheet, recordings, cfg)
    sheet = stamp_decisions(sheet, cfg.get("decided_by", ""))
    write_decision_sheet(sheet, path, cfg)
    return sheet, len(new)


def clip_suggestion(value, rec) -> tuple[str, str]:
    """Suggested (action, value) for a ``possible_cell_loss`` flag. 01 stores the suggested clip
    in the flag's value: seconds to keep (single-sweep recordings) or the number of sweeps to keep
    (episodic recordings); NaN when only a comment was found, 0 when the cell was lost in sweep 1."""
    n = int(float(rec.get("sweep_count", 1) or 1)) if hasattr(rec, "get") else 1
    action = "keep_sweeps" if n > 1 else "keep_until_s"
    if value is None or pd.isna(value):
        return action, ""
    v = float(value)
    if v <= 0:
        return "exclude", ""
    if n > 1:
        return action, format_sweep_list(range(1, int(v) + 1))
    return action, f"{v:g}"


def complete_manual_rows(sheet: pd.DataFrame, recordings: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Fill the empty cells of rows the user added with flag ``manual`` (severity, cell tag,
    protocol, allowed actions). Cells already filled in are never changed."""
    sheet = sheet.copy()
    info = recordings.set_index("recording_id")
    allowed = ", ".join(cfg["actions"].get(MANUAL_FLAG, {"allowed": ["keep_sweeps", "keep_until_s", "exclude"]})["allowed"])
    for i, r in sheet[sheet["flag"].astype(str).str.strip() == MANUAL_FLAG].iterrows():
        rec = info.loc[r["recording_id"]] if r["recording_id"] in info.index else None
        fill = {"severity": "review", "allowed_actions": allowed,
                "cell_tag": "" if rec is None or pd.isna(rec.get("cell_tag")) else str(rec.get("cell_tag")),
                "protocol": "" if rec is None or pd.isna(rec.get("abf_family")) else str(rec.get("abf_family")),
                "detail": "added by hand"}
        for col, val in fill.items():
            if not str(r[col]).strip():
                sheet.at[i, col] = val
    return sheet


def stamp_decisions(sheet: pd.DataFrame, initials: str, today: str | None = None) -> pd.DataFrame:
    """Fill in ``decided_by`` (``initials``) and ``decided_on`` (today, YYYY-MM-DD) for rows that
    have a decision but leave those cells empty. Cells already filled in are never changed.
    The date is that of the first run that sees the decision."""
    sheet = sheet.copy()
    today = today or date.today().isoformat()
    has = sheet["decision"].astype(str).str.strip() != ""
    for col, val in (("decided_by", str(initials or "").strip()), ("decided_on", today)):
        empty = sheet[col].astype(str).str.strip() == ""
        if val:
            sheet.loc[has & empty, col] = val
    return sheet


def write_decision_sheet(sheet: pd.DataFrame, path: Path, cfg: dict) -> None:
    """Write the sheet as Excel with a dropdown in the 'decision' column."""
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation

    path = Path(path)
    try:
        with pd.ExcelWriter(path, engine="openpyxl") as xw:
            sheet.to_excel(xw, sheet_name="decisions", index=False)
            ws = xw.sheets["decisions"]
            actions = sorted({a for spec in cfg["actions"].values() for a in spec["allowed"]} | {"accept", "exclude"})
            col = get_column_letter(SHEET_COLUMNS.index("decision") + 1)
            dv = DataValidation(type="list", formula1='"' + ",".join(actions) + '"', allow_blank=True)
            ws.add_data_validation(dv)
            dv.add(f"{col}2:{col}{max(len(sheet) + 200, 201)}")
            widths = {"detail": 60, "abf_filename": 26, "recording_id": 32, "note": 30, "allowed_actions": 30}
            for i, c in enumerate(SHEET_COLUMNS, 1):
                ws.column_dimensions[get_column_letter(i)].width = widths.get(c, 16)
            ws.freeze_panes = "A2"
    except PermissionError as exc:
        raise PermissionError(f"Close {path} in Excel and run again.") from exc


# --------------------------------------------------------------------------- step 3: apply decisions
def validate_decisions(sheet: pd.DataFrame, cfg: dict, recordings: pd.DataFrame | None = None) -> pd.DataFrame:
    """Check filled-in decisions. Returns the sheet with 'decision_status':
    '' (not decided), 'ok', or 'invalid: <reason>'. With ``recordings`` (01's recordings.csv),
    clips are also checked against the recording: ``keep_sweeps`` only for episodic recordings
    and within their sweep count, ``keep_until_s`` only for single-sweep recordings and
    shorter than the recording."""
    sheet = sheet.copy()
    rec = recordings.set_index("recording_id") if recordings is not None else None
    status = []
    for _, r in sheet.iterrows():
        d, v = str(r["decision"]).strip(), str(r["value"]).strip()
        allowed = [a.strip() for a in str(r["allowed_actions"]).split(",") if a.strip()]
        if not d:
            status.append("")
        elif allowed and d not in allowed:
            status.append(f"invalid: '{d}' not allowed for {r['flag']} (allowed: {', '.join(allowed)})")
        elif d in VALUE_REQUIRED and not v:
            status.append(f"invalid: '{d}' needs a value")
        elif d == "relabel" and v not in cfg["families"]:
            status.append(f"invalid: unknown family '{v}' (use one of {', '.join(cfg['families'])})")
        elif d == "notch" and not all(_is_number(x, positive=True) for x in v.replace("|", ";").split(";") if x.strip()):
            status.append(f"invalid: notch needs frequencies in Hz, e.g. '1.3' or '1.3; 2.6' (got '{v}')")
        elif d == "remove_mains" and v and not (_is_number(v, positive=True) and float(v.replace(",", ".")).is_integer()):
            status.append(f"invalid: remove_mains value = number of harmonics (whole number) or empty (got '{v}')")
        elif d in ("bias_current", "rescale") and not _is_number(v, positive=(d == "rescale")):
            status.append(f"invalid: '{v}' is not a {'positive ' if d == 'rescale' else ''}number")
        elif d == "exclude" and not str(r["note"]).strip():
            status.append("invalid: 'exclude' needs a note (reason)")
        elif d in ("keep_sweeps", "keep_until_s"):
            status.append(_clip_status(d, v, r, rec))
        else:
            status.append("ok")
    sheet["decision_status"] = status
    return sheet


def _clip_status(d: str, v: str, r, rec: pd.DataFrame | None) -> str:
    """'ok' or 'invalid: ...' for a keep_sweeps / keep_until_s decision."""
    info = rec.loc[r["recording_id"]] if rec is not None and r["recording_id"] in rec.index else None
    n = int(info["sweep_count"]) if info is not None and pd.notna(info.get("sweep_count")) else None
    if d == "keep_sweeps":
        try:
            sweeps = parse_sweep_list(v)
        except ValueError as exc:
            return f"invalid: keep_sweeps needs sweep numbers such as '1-2' or '1; 3' ({exc})"
        if n is not None and n < 2:
            return "invalid: keep_sweeps is for recordings with several sweeps; use keep_until_s"
        if n is not None and max(sweeps) > n:
            return f"invalid: the recording has {n} sweeps (got '{v}')"
        if n is not None and len(sweeps) == n:
            return "invalid: keep_sweeps keeps every sweep; use accept"
        return "ok"
    if not _is_number(v, positive=True):
        return f"invalid: keep_until_s needs a positive number of seconds (got '{v}')"
    if n is not None and n > 1:
        return "invalid: keep_until_s is for single-sweep recordings; use keep_sweeps"
    dur = float(info["total_duration_s"]) if info is not None and pd.notna(info.get("total_duration_s")) else None
    if dur is not None and float(v.replace(",", ".")) >= dur:
        return f"invalid: keep_until_s {v} s is not shorter than the recording ({dur:.0f} s); use accept"
    return "ok"


def _is_number(v: str, positive: bool = False) -> bool:
    try:
        x = float(v.replace(",", "."))
    except ValueError:
        return False
    return x > 0 if positive else True


def resolve(recordings: pd.DataFrame, flags: pd.DataFrame, auto: pd.DataFrame,
            sheet: pd.DataFrame, noise_cfg: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Combine auto-resolutions and decisions.

    Returns (status table with one row per recording, issue table with one row per flag
    and its resolution: auto_resolved / decided / pending / invalid / info / book).
    """
    auto_map = {(r.recording_id, r.flag): r for r in auto.itertuples()}
    dec_map = {(r["recording_id"], r["flag"]): r for _, r in sheet.iterrows()}
    manual = sheet[(sheet["flag"].astype(str).str.strip() == MANUAL_FLAG)
                   & sheet["recording_id"].isin(set(recordings["recording_id"]))]
    if len(manual):                    # rows added by hand count as review issues of their recording
        flags = pd.concat([flags, pd.DataFrame({
            "recording_id": manual["recording_id"], "abf_filename": manual["abf_filename"], "flag": MANUAL_FLAG,
            "severity": "review", "detail": manual["detail"].where(manual["detail"].astype(str).str.strip() != "",
                                                                   "added by hand"), "value": np.nan})],
            ignore_index=True)
    issues = []
    for _, f in flags.iterrows():
        key = (f["recording_id"], f["flag"])
        row = f.to_dict()
        if f["recording_id"] == "":
            row.update(resolution="book" if f["severity"] in ACTIONABLE else "info", action="", action_value="",
                       how="fix in the recording book, then re-run 01" if f["severity"] in ACTIONABLE else "")
        elif f["severity"] not in ACTIONABLE:
            row.update(resolution="info", action="", action_value="", how="")
        elif key in auto_map:
            a = auto_map[key]
            row.update(resolution="auto_resolved", action=a.action,
                       action_value="" if pd.isna(a.value) else f"{a.value:g}", how=a.how)
        elif key in dec_map and dec_map[key]["decision_status"] == "ok":
            d = dec_map[key]
            who = " ".join(str(x) for x in (d["decided_by"], d["decided_on"]) if str(x).strip())
            how = " ".join(x for x in (str(d["note"]).strip(), f"({who})" if who else "") if x)
            row.update(resolution="decided", action=d["decision"], action_value=d["value"], how=how)
        elif key in dec_map and str(dec_map[key]["decision_status"]).startswith("invalid"):
            row.update(resolution="invalid", action=dec_map[key]["decision"], action_value=dec_map[key]["value"],
                       how=dec_map[key]["decision_status"])
        else:
            row.update(resolution="pending", action="", action_value="", how="decision needed in decisions.xlsx")
        issues.append(row)
    issues = pd.DataFrame(issues)
    issues = _conflicting_decisions(issues)

    status_rows = []
    for _, r in recordings.iterrows():
        mine = issues[issues["recording_id"] == r["recording_id"]]
        acted = mine[mine["resolution"].isin(["auto_resolved", "decided"])]
        actions = dict(zip(acted["action"], acted["action_value"]))
        if "exclude" in actions:
            state = "excluded"
        elif mine["resolution"].isin(["pending", "invalid"]).any():
            state = "pending"
        else:
            state = "ready"
        status_rows.append({"recording_id": r["recording_id"], "state": state,
                            **corrections_for(r, actions, noise_cfg),
                            "open_issues": "; ".join(mine.loc[mine["resolution"].isin(["pending", "invalid"]), "flag"])})
    return pd.DataFrame(status_rows), issues


def _conflicting_decisions(issues: pd.DataFrame) -> pd.DataFrame:
    """The same action with different values on two rows of one recording (e.g. relabel
    spontaneous and relabel ramp) cannot both apply: those rows become invalid."""
    if issues.empty:
        return issues
    issues = issues.copy()
    acted = issues[issues["resolution"].isin(["auto_resolved", "decided"])]
    for (rid, action), g in acted.groupby(["recording_id", "action"]):
        values = {str(v).strip() for v in g["action_value"]}
        if len(values) > 1:
            issues.loc[g.index, "resolution"] = "invalid"
            issues.loc[g.index, "how"] = f"conflicting {action} decisions for this recording: {', '.join(sorted(values))}"
    return issues


def corrections_for(rec: pd.Series, actions: dict, noise_cfg: dict | None = None) -> dict:
    """What a protocol analysis must apply to this recording (originals stay unchanged).
    Noise corrections (decisions ``remove_mains`` [harmonics] and ``notch`` <Hz; Hz>) become
    ``mains_Hz`` / ``mains_harmonics`` / ``mains_window_s`` and ``notch_Hz`` / ``notch_Q``
    (defaults: ``noise_corrections`` in config), applied in memory by noise.correct (04-07)."""
    kinds = str(rec.get("adc_kinds", "")).split(" | ")
    abf_family = rec.get("abf_family")
    family = actions.get("relabel") or (abf_family if isinstance(abf_family, str) else "")
    v_adc = next((i for i, k in enumerate(kinds) if k == "voltage"), None)
    i_adc = next((i for i, k in enumerate(kinds) if k == "current"), None)
    cmd = rec.get("command_dac")
    dacs = [d for d in ("" if pd.isna(cmd) else str(cmd)).split(",") if d.strip().isdigit()]
    if "command_as_current" in actions:
        current = f"command_DAC{dacs[0]}" if dacs else "command"
    elif "voltage_only" in actions:
        current = "none"
    else:
        current = f"measured_ADC{i_adc}" if i_adc is not None else "none"
    scale = 1.0 / float(str(actions["rescale"]).replace(",", ".")) if "rescale" in actions else 1.0
    bias = float(str(actions["bias_current"]).replace(",", ".")) if "bias_current" in actions else np.nan
    nz = {**NOISE_DEFAULTS, **(noise_cfg or {})}
    mains = {"mains_Hz": np.nan, "mains_harmonics": np.nan, "mains_window_s": np.nan}
    if "remove_mains" in actions:
        v = str(actions["remove_mains"]).strip().replace(",", ".")
        mains = {"mains_Hz": float(nz["mains_Hz"]), "mains_harmonics": int(float(v)) if v else int(nz["mains_harmonics"]),
                 "mains_window_s": float(nz["mains_window_s"])}
    notch = {"notch_Hz": "", "notch_Q": np.nan}
    if "notch" in actions:
        notch = {"notch_Hz": "; ".join(x.strip().replace(",", ".") for x in str(actions["notch"]).replace("|", ";").split(";")
                                       if x.strip()), "notch_Q": float(nz["notch_Q"])}
    keep_sweeps = format_sweep_list(parse_sweep_list(actions["keep_sweeps"])) if "keep_sweeps" in actions else ""
    keep_until = float(str(actions["keep_until_s"]).replace(",", ".")) if "keep_until_s" in actions else np.nan
    text = [f"{k}{' ' + str(v) if str(v) else ''}" for k, v in actions.items()]
    return {"family": family, "voltage_source": f"ADC{v_adc}" if v_adc is not None else "none",
            "current_source": current, "voltage_scale": scale, "bias_current_pA": bias, **mains, **notch,
            "keep_sweeps": keep_sweeps, "keep_until_s": keep_until, "corrections": "; ".join(text)}


# --------------------------------------------------------------------------- step 4: review figures
def review_trace(rec: dict, out_stem: Path, zoom_ms: float = 200.0, dpi: int = 110) -> Path:
    """One PNG per ready recording: the trace as recorded (top) and as the analyses will read it
    after the decisions (bottom): clip (removed part in grey), voltage rescaling and noise
    correction. Relabel and bias current do not change the trace; they are written in the title.
    With a noise correction, a ``zoom_ms`` window between spikes shows raw vs corrected.

    ``rec``: a row of analysis_ready.csv merged with 01's recordings.csv (needs original_path,
    clamp_mode, voltage_source, adc_kinds, label, abf_family, family, corrections)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .abf import clip_of, open_abf, standard_scale
    from .noise import correct
    from .utils import envelope

    cc = rec.get("clamp_mode") == "current_clamp"
    kinds = str(rec.get("adc_kinds", "")).split(" | ")
    if cc and str(rec.get("voltage_source", "")).startswith("ADC"):
        adc = int(str(rec["voltage_source"]).replace("ADC", ""))
    else:
        adc = next((i for i, k in enumerate(kinds) if k == "current"), 0)
    abf = open_abf(rec["original_path"])
    scale_u, unit = standard_scale(abf.adcUnits[adc])
    fs = float(abf.dataRate)
    keep, until = clip_of(rec)
    vs = rec.get("voltage_scale")
    vscale = float(vs) if cc and vs is not None and pd.notna(vs) else 1.0
    raw = []
    for s in range(abf.sweepCount):
        abf.setSweep(s, channel=adc)
        raw.append(np.asarray(abf.sweepY, dtype=float) * scale_u)
    del abf
    n = len(raw)
    episodic = n > 1
    kept = set(range(n)) if keep is None else set(keep)
    after, zoom = [], None
    for s, y in enumerate(raw):
        t = np.arange(y.size) / fs
        if s not in kept:
            after.append(None)
            continue
        v = y * vscale
        if cc and (pd.notna(rec.get("mains_Hz")) or str(rec.get("notch_Hz") or "").strip() not in ("", "nan")):
            k = slice(None) if until is None else t <= until      # 04/07 correct only the kept part
            v = v.copy()
            v[k], _ = correct(t[k], v[k], rec)
            if zoom is None:
                zoom = _quiet_window(t, y * vscale, v, fs, zoom_ms, until)
        after.append(v)

    has_zoom = zoom is not None
    fig = plt.figure(figsize=(10, 5.6 if not has_zoom else 7.6), constrained_layout=True)
    g = fig.add_gridspec(3 if has_zoom else 2, 1, height_ratios=[1, 1, 0.9][: 3 if has_zoom else 2])
    a0, a1 = fig.add_subplot(g[0]), fig.add_subplot(g[1])
    ylab = f"{'Vm' if unit == 'mV' else 'I'} ({unit})"
    for s, y in enumerate(raw):
        t = np.arange(y.size) / fs
        te, ye = envelope(t, y, 3000)
        a0.plot(te, ye, color="k" if not episodic else plt.cm.viridis(s / max(n - 1, 1)), lw=0.5)
        v = after[s]
        if v is None:
            a1.plot(te, ye, color="0.82", lw=0.5)                   # sweep removed by keep_sweeps
            continue
        te, ve = envelope(t, v, 3000)
        if until is not None:
            k = te <= until
            a1.plot(te[~k], ve[~k], color="0.82", lw=0.5)
            a1.plot(te[k], ve[k], color="k" if not episodic else plt.cm.viridis(s / max(n - 1, 1)), lw=0.5)
            a1.axvline(until, color="#c2410c", lw=1.2, ls="--")
        else:
            a1.plot(te, ve, color="k" if not episodic else plt.cm.viridis(s / max(n - 1, 1)), lw=0.5)
    a1.sharey(a0)
    label, abf_fam, fam = (str(rec.get(k) or "") for k in ("label", "abf_family", "family"))
    a0.set_title(f"{rec.get('abf_filename')} · as recorded · book label '{label}' · ABF: {abf_fam}"
                 + (f" · {n} sweeps overlaid" if episodic else ""), loc="left", fontsize=9)
    corr = [c.strip() for c in str(rec.get("corrections") or "").split(";")
            if c.strip() and c.strip() != "accept" and not c.strip().startswith("bias_current")]
    bias = rec.get("bias_current_pA")
    a1.set_title(f"as analysed: {fam}" + (" · " + " · ".join(corr) if corr else " · no changes")
                 + (f" · bias {float(bias):g} pA (not in the trace)" if bias is not None and pd.notna(bias) else ""),
                 loc="left", fontsize=9, color="#c2410c" if corr else "k")
    for a in (a0, a1):
        a.set_ylabel(ylab)
        a.spines[["top", "right"]].set_visible(False)
    a1.set_xlabel("time in sweep (s)" if episodic else "time (s)")
    if has_zoom:
        a2 = fig.add_subplot(g[2])
        tz, yz, vz = zoom
        a2.plot(tz * 1e3, yz, color="0.6", lw=0.8, label="as recorded")
        a2.plot(tz * 1e3, vz, color="k", lw=0.8, label="noise-corrected")
        a2.set_xlabel("ms"); a2.set_ylabel(ylab); a2.legend(frameon=False, fontsize=8)
        a2.set_title(f"{zoom_ms:g} ms between spikes", loc="left", fontsize=9)
        a2.spines[["top", "right"]].set_visible(False)
    out_stem = Path(out_stem)
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    path = out_stem.with_suffix(".png")
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def _quiet_window(t, raw, corrected, fs, zoom_ms, until):
    """(t, raw, corrected) of the first ``zoom_ms`` window (after 1 s, before ``until``) without a
    fast rise (dV/dt > 10 mV/ms, i.e. no spike), or of the first window if there is none."""
    n = max(2, int(zoom_ms * 1e-3 * fs))
    end = raw.size if until is None else min(raw.size, int(until * fs))
    steep = np.gradient(raw) * fs / 1e3 > 10
    for a in range(min(int(fs), max(0, end - n)), max(1, end - n), n // 2):
        if not steep[a:a + n].any():
            break
    else:
        a = 0
    return t[a:a + n] - t[a], raw[a:a + n], corrected[a:a + n]


def review_figures(recordings: pd.DataFrame, status: pd.DataFrame, out: Path, which: str = "all",
                   log=print) -> list[Path]:
    """Write ``output/review_traces/<recording_id>.png`` (``review_trace``) for every ready
    recording (``which = "all"``), only those with a change to the trace (``"changed"``: clip,
    rescale, noise correction), or none (``"none"``). Figures of recordings that are no longer
    ready are removed. Errors are logged per recording and never stop the run."""
    folder = Path(out) / "review_traces"
    if which == "none":
        return []
    ready = status[status["state"] == "ready"].merge(
        recordings[[c for c in ("recording_id", "abf_filename", "original_path", "clamp_mode", "adc_kinds", "label",
                                "abf_family") if c in recordings.columns]], on="recording_id")
    if which == "changed":
        changed = (ready["keep_sweeps"].astype(str).str.strip().isin(["", "nan"]) == False) \
            | ready["keep_until_s"].notna() | ready["mains_Hz"].notna() \
            | ~ready["notch_Hz"].astype(str).str.strip().isin(["", "nan"]) | (ready["voltage_scale"] != 1.0)
        ready = ready[changed]
    folder.mkdir(parents=True, exist_ok=True)
    keep_ids = set(ready["recording_id"])
    for f in folder.glob("*.png"):
        if f.stem not in keep_ids:
            f.unlink()
    paths = []
    for i, (_, r) in enumerate(ready.iterrows(), 1):
        try:
            paths.append(review_trace(r.to_dict(), folder / r["recording_id"]))
        except Exception as exc:                  # a figure must never stop 02
            log(f"review figure failed for {r['abf_filename']}: {exc!r}")
    log(f"review figures: {len(paths)} in {folder}")
    return paths


# --------------------------------------------------------------------------- step 4: organise
def organise(recordings: pd.DataFrame, status: pd.DataFrame, meta_cfg: dict, out: Path, log=print) -> pd.DataFrame:
    """Copy READY recordings into ``output/protocol_sorted/<family folder>/`` (SHA-256 verified)
    and remove derived copies of recordings that are no longer ready. Returns the copy manifest."""
    sorted_root = out / "protocol_sorted"
    ready = status[status["state"] == "ready"].merge(
        recordings[["recording_id", "abf_filename", "original_path", "label", "sha256"]], on="recording_id")
    cls = pd.DataFrame({"recording_id": ready["recording_id"], "abf_filename": ready["abf_filename"],
                        "original_path": ready["original_path"], "label": ready["label"],
                        "abf_family": ready["family"], "classification_status": "confirmed", "review_reason": ""})
    manifest = copy_sorted(cls, ready, meta_cfg, sorted_root, overwrite=False, log=lambda *_: None)
    expected = {Path(p).resolve() for p in manifest.get("destination_path", [])}
    for f in sorted_root.rglob("*.abf") if sorted_root.exists() else []:
        if f.resolve() not in expected:
            f.unlink()
            log(f"removed stale copy (recording no longer ready or changed protocol): {f.relative_to(out)}")
    for d in sorted(sorted_root.rglob("*"), reverse=True) if sorted_root.exists() else []:
        if d.is_dir() and not any(d.iterdir()):
            d.rmdir()
    return manifest


# --------------------------------------------------------------------------- step 5: report
def write_outputs(recordings: pd.DataFrame, status: pd.DataFrame, issues: pd.DataFrame,
                  manifest: pd.DataFrame, out: Path, run_id: str) -> list[Path]:
    """Write analysis_ready.csv, issues_report.csv and issues_report.md."""
    from . import __version__

    ready = status[status["state"] == "ready"].merge(
        recordings[["recording_id", "cell_tag", "abf_filename", "clamp_mode", "original_path", "sha256"]],
        on="recording_id")
    if not manifest.empty:
        ready = ready.merge(manifest[["recording_id", "destination_path"]].rename(
            columns={"destination_path": "sorted_path"}), on="recording_id", how="left")
    cols = ["recording_id", "cell_tag", "abf_filename", "family", "clamp_mode", "voltage_source", "current_source",
            "voltage_scale", "bias_current_pA", "mains_Hz", "mains_harmonics", "mains_window_s", "notch_Hz", "notch_Q",
            "keep_sweeps", "keep_until_s", "corrections", "sorted_path", "original_path", "sha256"]
    ready = ready[[c for c in cols if c in ready.columns]].assign(analysis_run_id=run_id, package_version=__version__)
    paths = [out / "analysis_ready.csv", out / "issues_report.csv", out / "issues_report.md"]
    ready.to_csv(paths[0], index=False)
    issues.assign(analysis_run_id=run_id).to_csv(paths[1], index=False)
    paths[2].write_text(report_markdown(recordings, status, issues, run_id), encoding="utf-8")
    return paths


def report_markdown(recordings: pd.DataFrame, status: pd.DataFrame, issues: pd.DataFrame, run_id: str) -> str:
    st = status.merge(recordings[["recording_id", "abf_filename", "cell_tag"]], on="recording_id")
    L = [f"# Issues report ({date.today().isoformat()}, run {run_id})", "",
         f"- Recordings: {len(st)} | ready: {(st['state'] == 'ready').sum()} | "
         f"pending: {(st['state'] == 'pending').sum()} | excluded: {(st['state'] == 'excluded').sum()}", ""]
    ready_fam = st[st["state"] == "ready"]["family"].value_counts()
    if len(ready_fam):
        L += ["Ready per protocol: " + ", ".join(f"{k} {v}" for k, v in ready_fam.items()), ""]
    L += ["## Issues by type", "", "| flag | severity | auto_resolved | decided | pending | invalid | info/book |",
          "|---|---|---|---|---|---|---|"]
    for (flag, sev), g in issues.groupby(["flag", "severity"]):
        c = g["resolution"].value_counts()
        L.append(f"| {flag} | {sev} | {c.get('auto_resolved', 0)} | {c.get('decided', 0)} | {c.get('pending', 0)} | "
                 f"{c.get('invalid', 0)} | {c.get('info', 0) + c.get('book', 0)} |")
    for title, res in (("Automatically resolved", "auto_resolved"), ("Decided", "decided"),
                       ("Pending: fill in decisions.xlsx", "pending"), ("Invalid decisions", "invalid"),
                       ("Recording-book issues: fix in the book, then re-run 01", "book"),
                       ("Notes (no action needed)", "info")):
        g = issues[issues["resolution"] == res]
        if g.empty:
            continue
        L += ["", f"## {title} ({len(g)})", "", "| file | flag | action | how / detail |", "|---|---|---|---|"]
        for _, r in g.iterrows():
            act = f"{r['action']} {r['action_value']}".strip()
            txt = r["how"] if res in ("auto_resolved", "decided", "invalid") else r["detail"]
            L.append(f"| {r['abf_filename'] or '-'} | {r['flag']} | {act or '-'} | {str(txt).replace('|', '/')} |")
    excl = st[st["state"] == "excluded"]
    if len(excl):
        L += ["", f"## Excluded ({len(excl)})", ""] + [f"- {r['abf_filename']}: {r['corrections']}" for _, r in excl.iterrows()]
    return "\n".join(L) + "\n"
