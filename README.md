# Dominant-Region Markov States (DRMS) for cross-subject seizure detection

Code and result tables for the paper
"Dominant-Region Markov States of Scalp EEG for Cross-Subject Seizure Detection"
(H. Akbari, H. Shamsi, N. Alizadeh, M. T. Sadiq, H. Djalali, M. Mete).

The code is written in Python 3.12. It extracts dominant-region Markov states (DRMS),
band-adaptive ordinal patterns (OP) and band power (BP) from the CHB-MIT Scalp EEG Database,
and evaluates them and all baselines under nested leave-one-subject-out validation.

## Naming
Some identifiers in the code use earlier names. `MTS` in the code is DRMS in the paper,
`MOP` is OP, and `MORSE` is the full proposed feature set (DRMS + OP + BP).

## Contents
- `code/morse/` package with data loading (`data.py`), feature extraction (`features.py`),
  dataset assembly (`dataset.py`) and nested LOSO evaluation with event scoring (`evaluation.py`)
- `code/` run scripts for download, feature extraction, experiments, statistics, tables and figures
- `results/` summary of all 27 configurations, per-subject results, statistical tests,
  bootstrap confidence intervals and the window-level cross-validation comparison
- The EEG data are not included. Download the BIDS version of CHB-MIT from Zenodo
  (record 10259996) or the original database from PhysioNet.

## Reproduce
```
python -m venv venv
venv\Scripts\pip install -r code\requirements.txt
cd code
powershell -File download_bids_zenodo.ps1
powershell -File pipeline_loop.ps1
python verify_labels.py ../data/bids/BIDS_CHB-MIT ../data/features
python -c "from pathlib import Path; from morse.dataset import assemble; assemble(Path('../data/features'), Path('../data/assembled'))"
powershell -File run_all.ps1
python merge_results.py ../results
python leakage_demo.py --asm ../data/assembled --out ../results
python paper_analyses.py
python make_latex_tables.py
python make_figures.py
```
All random choices use seed 0.

## Protocol summary
18 bipolar channels at 256 Hz, zero-phase band-pass 0.5 to 45 Hz, non-overlapping 4-s windows.
The outer loop holds out one subject (chb01 and chb21 together, 23 subjects). An inner 4-fold
subject-grouped cross-validation on the training subjects selects the L2 strength of a
class-balanced logistic regression and two alarm thresholds. Features are aligned per recording
session with the median and interquartile range of its first 60 minutes, without labels.

## License
MIT License, see LICENSE.
