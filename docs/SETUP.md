# Setup: a new computer, a new batch of data

This guide follows the route that works on a university-managed Windows PC: a user name with a space, no admin rights and `Documents` inside OneDrive. Work through it in order. Every command goes into **PowerShell**, or the VS Code terminal.

At the end, and every time new data arrive, run the **preflight check**:

```powershell
python -m ephys_analysis.check
```

It checks the environment, the data folder, the recording book and the decision sheet. It changes nothing. Every problem comes with what to do about it.

## A. New computer (once per computer)

### 1. Git and VS Code
```powershell
winget install --id Git.Git -e --source winget
winget install --id Microsoft.VisualStudioCode -e --source winget
```
**Close and reopen PowerShell**, then `git --version`. In VS Code, install the extensions **Python** and **Jupyter** (Microsoft).

### 2. Get the repository (outside OneDrive)
```powershell
mkdir $HOME\GitHub -Force; cd $HOME\GitHub
git clone https://github.com/liam-moran/ephys_analysis-package.git
cd ephys_analysis-package
git config --global user.name "Your Name"
git config --global user.email "the email address of your GitHub account"
```
The repository is private: a browser window asks for the GitHub sign-in the first time.

### 3. Miniforge (conda), installed in a path **without spaces**
Conda breaks in folders whose path contains a space (e.g. `C:\Users\First Last`). `C:\` itself is often not writable on managed PCs.
1. Download `Miniforge3-Windows-x86_64.exe` from <https://github.com/conda-forge/miniforge/releases/latest>.
2. Install **Just Me**, to **`C:\Users\Public\miniforge3`**.

### 4. Make PowerShell know `conda`
`conda init` writes to the wrong profile when `Documents` is redirected to OneDrive. Write the hook into the profile PowerShell actually reads:
```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
New-Item -ItemType File -Path $PROFILE -Force | Out-Null; Add-Content $PROFILE '(& "C:\Users\Public\miniforge3\Scripts\conda.exe" "shell.powershell" "hook") | Out-String | Invoke-Expression'
```
Close and reopen PowerShell, then run `conda --version`; the prompt shows `(base)`. If `conda` works in PowerShell but not in the VS Code terminal, run the second line once more in the VS Code terminal.

### 5. The environment and the package
From the repository folder (`Test-Path environment.yml` must print `True`):
```powershell
mamba env create -f environment.yml
conda activate jaap_ephys
python -m pip install -e . --config-settings editable_mode=compat
python -m ipykernel install --user --name jaap_ephys --display-name "Python (jaap_ephys)"
python -m pytest -q
```
- **`mamba`** does the same as `conda env create`, but faster and with progress bars. If it seems stuck, check from a second window with `conda env list`.
- **`editable_mode=compat`** lets VS Code see the package. Without it, the code runs, but VS Code underlines `import ephys_analysis`.
- **`pytest`:** all tests pass. About 20 are *skipped* when `data/example_data` is not present; that is expected.

### 6. VS Code
- **Open the folder:** File → Open Folder → the repository.
- **Scripts:** Ctrl+Shift+P → *Python: Select Interpreter* → `jaap_ephys`.
- **Notebooks:** *Select Kernel* (top right) → **Python (jaap_ephys)**.

### 7. Check
```powershell
python -m ephys_analysis.check
```

### Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `git` / `conda` / `winget` "not recognized" | not installed, or the terminal was opened before installing | install, then close **every** PowerShell / VS Code window and reopen |
| installer: "destination folder contains spaces" | user name with a space | install to `C:\Users\Public\miniforge3` |
| installer: "path not writable" | managed PC blocks `C:\` | `C:\Users\Public\…`, or ask IT |
| `conda` works once, "not recognized" after reopening | profile written to the non-OneDrive `Documents` | step 4 (the `$PROFILE` line) |
| red error when PowerShell opens: "running scripts is disabled" | execution policy | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| `environment.yml` not found | wrong folder | `cd` into the repository; `Test-Path environment.yml` |
| `conda env create` shows nothing for minutes | it is solving / downloading (~1 GB) | wait, or Ctrl+C and use `mamba env create -f environment.yml` |
| prompt still `(base)`, `jaap_ephys` not in `conda env list` | the environment was never created | step 5 again, read the last lines of output |
| `No module named 'ephys_analysis'` | package not installed in this environment, or wrong environment / kernel | `conda activate jaap_ephys`; `python -m pip install -e . --config-settings editable_mode=compat`; select the kernel |
| VS Code underlines `import ephys_analysis`, code runs | Pylance cannot see a normal editable install | reinstall with `editable_mode=compat`, then *Developer: Reload Window* |
| notebook kernel dies | hidden error | run the same subproject's `run.py` in the terminal: it prints the error |
| `PermissionError` writing outputs or `decisions.xlsx` | file open in Excel, or OneDrive syncing | close it in Excel; pause OneDrive sync during long runs |

## B. A new batch of data (same study)

**There are no naming or folder rules for the data:**
- **Recordings:** copy the new recording folders **anywhere under `data/`**, any names and any nesting. Every `.abf` under `data/` is found.
- **Book:** copy the updated recording book into `data/` too, under any file name. The pipeline uses the workbook with a *Recording Log* sheet and a *Recording Name* column. If there are several, it uses the most recently modified one and says which ones it ignored. To force one, write its name in `paths.recording_book` (`01_ephys_meta-org/config.yaml`).
- **Identical copies** of a file, e.g. the example data, are counted once.
- **Names that differ only in repeated underscores** (Clampex `A__0000` vs book `A_0000`) are matched, and reported as `info`.
- **Each recording keeps its `recording_id`** (`<file name>__<content hash>`) however the folders are organised. Your decisions in `decisions.xlsx` therefore stay valid when folders are moved or renamed.

**Steps:**
1. Copy the data and the updated book into `data/`. Close the book in Excel.
2. Run `python -m ephys_analysis.check`. Read the warnings:
   - recordings not in the book get no Cell Tag, so add their rows to the book;
   - book rows without a Cell Tag;
   - which book was used.
3. Run `python 01_ephys_meta-org/run.py --fresh`, then `python 02_ephys_anomaly-fix/run.py`.
4. Open `02_ephys_anomaly-fix/decisions.xlsx`. Fill in only the **new** rows; earlier decisions stay. Close it and run 02 again.
5. Run 03 → 10 with `--overwrite` (see the root README).

## C. A new study
Use a new clone of the repository with its own `data/`. Do not copy `decisions.xlsx` from another study: 02 creates an empty one. Check the study settings listed in the root README under "Using the pipeline on a new dataset".
