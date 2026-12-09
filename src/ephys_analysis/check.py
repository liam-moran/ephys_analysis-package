"""Preflight check: is this computer and this data folder ready for the pipeline?

Run from anywhere inside the repository::

    python -m ephys_analysis.check

Read-only. Prints one line per check, ``[ OK ]``, ``[WARN]`` or ``[FAIL]``, each problem with
what to do about it. Exit code 1 if anything failed. Run it on every new computer and before
every new batch of data.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import os
import sys
from collections import Counter
from pathlib import Path

OK, WARN, FAIL = "OK", "WARN", "FAIL"

# Same minimums as pyproject.toml (import name, distribution name, minimum version).
REQUIRED = [("numpy", "numpy", "1.24"), ("pandas", "pandas", "2.0"), ("scipy", "scipy", "1.10"),
            ("matplotlib", "matplotlib", "3.7"), ("pyabf", "pyabf", "2.3"), ("openpyxl", "openpyxl", "3.1"),
            ("yaml", "PyYAML", "6.0")]
OPTIONAL = [("ipykernel", "ipykernel", "notebooks"), ("pytest", "pytest", "tests"), ("seaborn", "seaborn", "09 / 10 plots")]


def _version_tuple(v: str) -> tuple:
    out = []
    for part in v.split(".")[:3]:
        num = "".join(ch for ch in part if ch.isdigit())
        out.append(int(num) if num else 0)
    return tuple(out)


def check_environment(repo: Path) -> list[tuple[str, str]]:
    """Python, interpreter, packages and where ``ephys_analysis`` is imported from."""
    res = []
    v = sys.version_info
    res.append((OK if v >= (3, 10) else FAIL,
                f"Python {v.major}.{v.minor}.{v.micro}" + ("" if v >= (3, 10) else
                " (needs 3.10 or newer: activate the jaap_ephys environment)")))
    env = os.environ.get("CONDA_DEFAULT_ENV", "")
    exe = sys.executable
    if env == "base":
        res.append((WARN, f"conda environment 'base' is active ({exe}). Run: conda activate jaap_ephys"))
    else:
        res.append((OK, f"interpreter: {exe}" + (f" (conda env '{env}')" if env else "")))
    for mod, dist, minimum in REQUIRED:
        try:
            importlib.import_module(mod)
            have = importlib.metadata.version(dist)
        except Exception:
            res.append((FAIL, f"package {dist} missing. Run: python -m pip install -e .  (in the repository folder)"))
            continue
        good = _version_tuple(have) >= _version_tuple(minimum)
        res.append((OK if good else FAIL, f"{dist} {have}" + ("" if good else f" (needs >= {minimum})")))
    for mod, dist, use in OPTIONAL:
        try:
            importlib.import_module(mod)
        except Exception:
            res.append((WARN, f"{dist} missing (needed for {use}). Run: python -m pip install {dist}"))
    pkg = Path(__file__).resolve().parent
    src = (repo / "src" / "ephys_analysis").resolve()
    if pkg == src:
        res.append((OK, f"ephys_analysis imported from this repository ({pkg})"))
    else:
        res.append((FAIL, f"ephys_analysis is imported from {pkg}, not from this repository. In the "
                          "repository folder run: python -m pip install -e . --config-settings editable_mode=compat"))
    if "onedrive" in str(repo).lower():
        res.append((WARN, "the repository is inside OneDrive: syncing can lock files (Excel, outputs) and "
                          "slow down runs. A folder outside OneDrive (e.g. %USERPROFILE%\\GitHub) is safer."))
    return res


def check_data(repo: Path, log=lambda *_: None) -> list[tuple[str, str]]:
    """ABFs, recording book, name matching, identical copies, stale decisions."""
    import pandas as pd

    from .metadata import (book_columns, find_abf_files, find_recording_book, make_recording_id, normalise_key,
                           _plain_key, unique_files)
    from .utils import load_config, repo_path

    res = []
    try:
        cfg = load_config(repo / "01_ephys_meta-org")
    except Exception as exc:
        return [(FAIL, f"cannot read 01_ephys_meta-org/config.yaml: {exc}")]

    root = repo_path(cfg, cfg["paths"]["abf_root"])
    if not root.exists():
        return res + [(FAIL, f"data folder {root} does not exist. Create it and copy the recordings into it, "
                             "or fix paths.abf_root in 01_ephys_meta-org/config.yaml")]
    files = find_abf_files(root)
    if not files:
        return res + [(FAIL, f"no .abf files under {root}. Copy the recording folders into it.")]
    tops = Counter(f.relative_to(root).parts[0] if len(f.relative_to(root).parts) > 1 else "(directly in data)"
                   for f in files)
    res.append((OK, f"{len(files)} ABF files under {root.name}/: "
                    + ", ".join(f"{k} ({n})" for k, n in sorted(tops.items()))))
    kept, copies = unique_files(files, root, log=log)
    n_copies = sum(map(len, copies.values()))
    if n_copies:
        ex = next(iter(copies.values()))[0]
        res.append((WARN, f"{n_copies} files are identical copies of other files (e.g. {ex}); each is "
                          f"counted once, {len(kept)} unique recordings. Fine if intended (e.g. example data)."))
    ids = {make_recording_id(f, sha) for f, sha in kept}

    b = cfg["recording_book"]
    cols = book_columns(cfg)
    try:
        book_path, others, how = find_recording_book(cfg["paths"].get("recording_book"), root, repo,
                                                     b["sheets"]["recording_log"], b["key_column"])
    except FileNotFoundError as exc:
        return res + [(FAIL, str(exc))]
    res.append((OK, f"recording book: {book_path.name} ({how})"))
    if others:
        res.append((WARN, f"other recording books not used: {', '.join(p.name for p in others)}. If the "
                          "wrong one was picked, write its name in paths.recording_book (01 config), or move "
                          "the old one out of data/."))
    try:
        with pd.ExcelFile(book_path) as xls:
            missing_sheets = [s for s in b["sheets"].values() if s not in xls.sheet_names]
            book = pd.read_excel(xls, sheet_name=b["sheets"]["recording_log"], dtype=object)
    except PermissionError:
        return res + [(FAIL, f"cannot open {book_path.name}: close it in Excel and run again")]
    book.columns = [str(c).strip() for c in book.columns]
    if missing_sheets:
        res.append((WARN, f"book sheets missing: {', '.join(missing_sheets)} (animal / slice details will be empty)"))
    need = [b["key_column"], cols["cell_tag"], cols["animal"], cols["slice"], cols["date"], cols["protocol"]]
    miss = [c for c in need if c not in book.columns]
    res.append((FAIL if b["key_column"] in miss or cols["cell_tag"] in miss else WARN if miss else OK,
                "book columns: " + ("all present" if not miss else
                f"missing {', '.join(miss)} (rename in the book, or set recording_book.columns in the 01 config)")))

    qcol, qvals = cols.get("quality"), b.get("quality_values") or {}
    if qcol and qcol in book.columns:
        rated = book[qcol].dropna().astype(str).str.strip()
        rated = rated[rated != ""]
        known = {str(w).strip().lower(): k for k, ws in qvals.items() for w in ws}
        counts = Counter(known.get(v.lower(), "other") for v in rated)
        odd = sorted({v for v in rated if v.lower() not in known})
        res.append((WARN if odd else OK,
                    f"recording quality ({qcol}): " + ", ".join(f"{k} {counts[k]}" for k in ("good", "unsure", "remove") if counts[k])
                    + f"; {len(book) - len(rated)} rows not rated. Remove = excluded automatically, Unsure = a row on the decision sheet"
                    + (f". Unknown values (handled as not rated): {', '.join(odd)}" if odd else "")))
    elif qcol:
        res.append((OK, f"recording quality: no '{qcol}' column in the book (optional)"))

    book = book[book[b["key_column"]].map(normalise_key) != ""]
    bkeys = Counter(book[b["key_column"]].map(normalise_key))
    dups = [k for k, n in bkeys.items() if n > 1]
    if dups:
        res.append((WARN, f"{len(dups)} recording names appear more than once in the book (not matched): "
                          + ", ".join(sorted(dups)[:5])))
    stems = [f.stem for f, _ in kept]
    matched = [s for s in stems if bkeys.get(normalise_key(s), 0) == 1]
    unmatched = [s for s in stems if bkeys.get(normalise_key(s), 0) == 0]
    raw_book = {normalise_key(v): _plain_key(v) for v in book[b["key_column"]]}
    normalised = [s for s in matched if _plain_key(s) != raw_book.get(normalise_key(s))]
    res.append((OK if not unmatched else WARN,
                f"{len(matched)} of {len(stems)} recordings found in the book"
                + (f"; not in the book ({len(unmatched)}): {', '.join(sorted(unmatched)[:8])}"
                   + (" ..." if len(unmatched) > 8 else "") + ". Add rows to the book (they get no Cell Tag)."
                   if unmatched else "")))
    if normalised:
        res.append((OK, f"{len(normalised)} names matched after reading repeated underscores as one "
                        f"(e.g. file {normalised[0]}); flagged as info"))
    abf_keys = {normalise_key(s) for s in stems}
    no_abf = [str(v) for v in book[b["key_column"]] if normalise_key(v) not in abf_keys]
    if no_abf:
        res.append((WARN, f"{len(no_abf)} book rows have no ABF in data/ (e.g. {', '.join(no_abf[:3])}). "
                          "Fine if those recordings are not copied yet."))
    if cols["cell_tag"] in book.columns:
        no_tag = book[book[cols["cell_tag"]].isna() | (book[cols["cell_tag"]].astype(str).str.strip() == "")]
        if len(no_tag):
            res.append((WARN, f"{len(no_tag)} book rows have no Cell Tag: "
                              + ", ".join(map(str, no_tag[b["key_column"]].head(5)))))

    try:
        dcfg = load_config(repo / "02_ephys_anomaly-fix")
        dpath = repo_path(dcfg, dcfg["decision_sheet"])
    except Exception:
        dpath = None
    if dpath is not None and dpath.exists():
        try:
            sheet = pd.read_excel(dpath, dtype=str).fillna("")
        except PermissionError:
            res.append((FAIL, f"cannot open {dpath.name}: close it in Excel and run again"))
            sheet = None
        if sheet is not None and "recording_id" in sheet:
            stale = sheet[(sheet["recording_id"] != "") & ~sheet["recording_id"].isin(ids)]
            by_name = Counter(f.name for f, _ in kept)
            fixable = stale["abf_filename"].map(lambda n: by_name.get(n, 0) == 1) if len(stale) else []
            n_fix = int(sum(fixable))
            if len(stale) == 0:
                res.append((OK, f"decisions.xlsx: all {len(sheet)} rows match current recordings"))
            else:
                lost = stale[[not x for x in fixable]]
                res.append((OK if len(lost) == 0 else WARN,
                            f"decisions.xlsx: {len(stale)} rows have an old recording_id; {n_fix} will be re-keyed "
                            "by file name when 02 runs (a backup is kept)"
                            + ("" if len(lost) == 0 else
                               f"; {len(lost)} match no recording ({', '.join(lost['abf_filename'].head(3))}): "
                               "re-enter those decisions, or start an empty sheet for a new study")))
    elif dpath is not None:
        res.append((OK, "decisions.xlsx: not created yet (02 creates it)"))
    return res


def main(argv=None) -> int:
    from .utils import find_repo_root

    here = Path(__file__).resolve().parents[2]
    try:
        repo = here if (here / "01_ephys_meta-org").exists() else find_repo_root()
    except FileNotFoundError:
        print("[FAIL] repository not found: run this inside the ephys_analysis-package folder")
        return 1
    print(f"Repository: {repo}\n\nEnvironment")
    results = check_environment(repo)
    for level, msg in results:
        print(f"  [{level:^4}] {msg}")
    print("\nData (hashing the ABF files; this can take a minute)")
    data = check_data(repo)
    for level, msg in data:
        print(f"  [{level:^4}] {msg}")
    all_res = results + data
    n_fail, n_warn = sum(l == FAIL for l, _ in all_res), sum(l == WARN for l, _ in all_res)
    print(f"\n{n_fail} problems, {n_warn} warnings."
          + (" Ready: run 01_ephys_meta-org/run.py." if not n_fail else " Fix the [FAIL] lines first."))
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
