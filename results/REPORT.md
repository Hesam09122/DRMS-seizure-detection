# Subject-independent seizure detection on CHB-MIT: MORSE versus conventional and pattern-based features under nested LOSO

Date: 12 December 2026. All numbers below come from `results/summary.csv`, `results/per_subject/*.csv`, `results/leakage_demo.csv` and `results/tables.md` (full table, all 27 configurations, per-subject AUPRC).

## 1. Data and protocol

- **Data.** CHB-MIT Scalp EEG Database, BIDS release (Zenodo record 10259996), which is the PhysioNet data reduced to the 18 double-banana channels. All 686 recordings were used: 983 h, 198 seizures, 24 sessions from 23 subjects (chb21 is a second session of chb01 and is held out together with it). The PhysioNet/AWS route was unreachable from this machine, which is why the BIDS copy was used. Three chb12 recordings use old 10-20 names (T3/T4/T5/T6) and were mapped to the modern names, so no recording was excluded. Every feature file was checked against its `events.tsv`.
- **Preprocessing (identical for every method).** 0.5-45 Hz zero-phase Butterworth band-pass and non-overlapping 4-s windows. A window is ictal if its centre lies inside an annotated seizure (2,902 of 884,609 windows, 0.33%).
- **Validation.** Nested leave-one-subject-out with 23 outer folds. Inside each fold, a subject-grouped 4-fold CV on the training subjects selects the L2 strength C (by mean per-subject AUPRC) and two decision thresholds. OP1 maximises mean window balanced accuracy. OP2 is the lowest threshold whose pooled false-alarm rate on the training subjects is at most 1/h. The held-out subject is scored on all of its continuous recordings at the natural prevalence. Every model is a StandardScaler plus class-balanced logistic regression, trained on all ictal windows and 1,500 random interictal windows per session.
- **Event scoring.** Causal 12-s moving average. Alarms within 28 s are merged, and events longer than 5 min are split, as in SzCORE. An event that overlaps a seizure detects it. Events within 60 s after a seizure are not counted as false alarms. FA/h is computed over interictal hours.
- **Statistics.** Two-sided Wilcoxon signed-rank tests on per-subject AUROC and AUPRC (n = 23), each against MORSE, with Holm correction over the 26 comparisons.

## 2. Methods compared

| Block | Description |
|---|---|
| BP | log absolute and relative power in 5 bands (Welch), 10 per channel |
| CONV | line length, variance, Hjorth mobility/complexity, skewness, kurtosis, zero-crossing rate, Teager energy, 8 per channel |
| SP | Spider Pattern (UP+DOWN 32-bin histogram, S = 8, W = 25, square-root), as specified in the SP papers |
| OP-fixed | ordinal-pattern histogram, broadband, m = 4, tau = 1 |
| MSPE | multiscale permutation entropy, m = 4, tau in {1, 2, 4, 8, 16} |
| MOP (MORSE) | band-adaptive ordinal patterns: per band, m = 4 with tau matched to the band period (26/11/6/3/2 samples); permutation entropy and monotone fraction |
| MTS (MORSE) | dominant-region Markov states: band envelopes averaged over 5 scalp regions, normalised by each region's own median over the preceding 5 min (causal), state = region with the largest normalised envelope at 16 Hz; per band: entropy rate, stay probability, maximum occupancy, occupancy entropy, mean and maximum log surge |
| align | label-free per-session robust z-score from the first 60 min of recording |
| pool | mean, SD, maximum and minimum over the 18 channels (montage-position invariant) |
| ctx | each feature's deviation from its own median over the preceding 5 min (causal) |

**MORSE** = pool(MOP) + pool(BP) + MTS, with align and ctx (220 features). It was specified before the full-data results. A pilot on partial data was run only to debug the harness, and it led to one change: C = 1e-4 was added to the grid.

TiltPat was not run, because it needs a referential 19-channel grid with a common average reference and CHB-MIT is recorded in a bipolar montage.

## 3. Main results (nested LOSO, 23 subjects)

Mean ± SD over subjects. Event sensitivity is pooled over 198 seizures. FA/h is pooled, and the per-subject median is in brackets. p-values are Holm-corrected Wilcoxon tests against MORSE.

| Configuration | #feat | AUROC | AUPRC | Event sen. (OP2) | FA/h (OP2) | p AUROC | p AUPRC |
|---|---|---|---|---|---|---|---|
| BP | 180 | 0.864 ± 0.203 | 0.256 ± 0.287 | 0.247 | 1.34 (0.06) | 0.16 | 0.18 |
| CONV+BP | 324 | 0.871 ± 0.193 | 0.265 ± 0.280 | 0.258 | 1.26 (0.07) | 0.21 | 0.32 |
| SP (Spider Pattern) | 576 | 0.712 ± 0.131 | 0.037 ± 0.053 | 0.071 | 0.98 (0.09) | <0.001 | <0.001 |
| OP-fixed | 432 | 0.641 ± 0.134 | 0.023 ± 0.034 | 0.076 | 0.73 (0.04) | <0.001 | <0.001 |
| MSPE | 90 | 0.625 ± 0.160 | 0.031 ± 0.053 | 0.116 | 0.99 (0.09) | <0.001 | <0.001 |
| CONV+BP + align + pool + ctx | 144 | 0.906 ± 0.118 | 0.331 ± 0.273 | 0.374 | 1.03 (0.11) | 0.23 | 1.00 |
| **MORSE** | 220 | **0.946 ± 0.050** | **0.333 ± 0.252** | **0.470** | 0.96 (0.14) | — | — |
| MORSE + CONV | 284 | 0.949 ± 0.047 | 0.353 ± 0.259 | 0.465 | 1.06 (0.13) | 0.94 | 0.25 |

At OP1 (maximum balanced accuracy), every method detects most seizures (MORSE 93%, BP 73%) but produces 8-23 false alarms per hour, which is not clinically usable. The OP2 column is therefore the relevant event-level operating point. The mean per-subject event sensitivity at OP2 is 0.60 for MORSE, 0.40 for BP and 0.52 for the strongest baseline.

## 4. Ablations of MORSE

| Variant | AUROC | AUPRC | Event sen. (OP2) | FA/h (OP2) | p AUROC | p AUPRC |
|---|---|---|---|---|---|---|
| MORSE (full) | 0.946 ± 0.050 | 0.333 | 0.470 | 0.96 | — | — |
| without ctx | 0.936 ± 0.057 | 0.290 | 0.404 | 0.89 | 0.26 | 0.17 |
| without alignment | 0.904 ± 0.136 | 0.269 | 0.424 | 1.37 | 0.12 | **0.009** |
| alignment on whole recording (transductive) | 0.907 ± 0.165 | 0.304 | 0.646 | 1.02 | 0.94 | 0.90 |
| per-channel instead of pooled | 0.896 ± 0.186 | 0.283 | 0.348 | 1.06 | **0.048** | 0.17 |
| without MTS | 0.899 ± 0.112 | 0.305 | 0.379 | 0.92 | **<0.001** | 1.00 |
| without MOP | 0.942 ± 0.069 | 0.324 | 0.485 | 0.94 | 1.00 | 1.00 |
| without BP | 0.911 ± 0.106 | 0.192 | 0.394 | 1.11 | **0.025** | **<0.001** |
| MOP replaced by fixed-delay MSPE | 0.945 ± 0.058 | 0.331 | 0.520 | 1.07 | 1.00 | 1.00 |
| MTS only (60 feat.) | 0.918 ± 0.086 | 0.188 | 0.439 | 1.02 | 0.21 | <0.001 |
| MOP only (80 feat.) | 0.701 ± 0.178 | 0.082 | 0.348 | 1.36 | <0.001 | <0.001 |

## 5. Leakage demonstration

Balanced set (all 2,902 ictal windows plus an equal number of random interictal windows). Values are balanced accuracy.

| Features | Classifier | Segment 10-fold CV | LOSO | Inflation |
|---|---|---|---|---|
| SP | 1-NN | 0.851 | 0.586 | +26.5 points |
| SP | LR | 0.740 | 0.589 | +15.1 |
| BP | 1-NN | 0.944 | 0.654 | +29.0 |
| BP | LR | 0.872 | 0.720 | +15.2 |
| MORSE blocks (no alignment) | 1-NN | 0.933 | 0.748 | +18.6 |
| MORSE blocks (no alignment) | LR | 0.888 | 0.764 | +12.4 |

A 1-NN classifier identifies the subject from interictal windows with 87% accuracy from BP, 67% from SP and 71% from MORSE features, against 4.3% chance. The features carry strong subject identity, which is what segment-level CV exploits.

## 6. What the numbers show

1. **MORSE gives the best and most consistent window-level discrimination**, with a mean AUROC of 0.946 and the smallest between-subject SD (0.050, against 0.118-0.203 for the baselines). It also detects the most seizures at about 1 false alarm per hour: 47% pooled against 25% for band power and 37% for the strongest baseline. However, its advantage over band-power or conventional features is **not statistically significant** after Holm correction with 23 subjects (AUROC p = 0.16-0.23), and its AUPRC is the same as a spectral baseline given the same alignment, pooling and context steps (0.333 vs 0.331).
2. **The component that carries the method is the Markov-state block (MTS).** Removing MTS lowers AUROC from 0.946 to 0.899 (p < 0.001), and MTS alone (60 features) reaches 0.918. The causal relative-to-own-baseline normalisation inside MTS appears to be the key ingredient.
3. **The band-adaptive ordinal-pattern block (MOP) adds nothing.** Removing it or replacing it with fixed-delay MSPE leaves every metric unchanged, and on its own it reaches AUROC 0.70. This part of the proposed design is not supported and should be dropped or reformulated.
4. **Label-free per-session alignment and channel pooling matter.** Without alignment, AUPRC falls to 0.269 (p = 0.009). With per-channel features instead of pooled ones, AUROC falls to 0.896 (p = 0.048), and the between-subject variance rises. Aligning on the whole recording (transductive) gives no advantage over the causal 60-min calibration.
5. **Pattern histograms generalise poorly across patients.** The Spider Pattern, fixed ordinal-pattern histograms and MSPE reach AUROC 0.62-0.72 under LOSO, with or without alignment and pooling, against 0.86-0.87 for band power. In this task their segment-level accuracy is driven mainly by subject identity.
6. **Absolute performance is modest, as expected for cross-patient CHB-MIT.** AUPRC is about 0.33 at 0.33% prevalence. At about 1 FA/h, roughly half of the seizures are detected. The pooled FA/h is dominated by one subject (sub-09: 740 of MORSE's 936 false alarms at OP2). Without sub-09 the pooled rate is 0.22/h, and the per-subject median is 0.14/h. Detection fails almost completely for sub-06, sub-13 and sub-16 (AUPRC ≤ 0.02).

## 7. Implications for an IEEE Transactions submission

- Reframe the contribution around the causal dominant-region Markov-state representation plus label-free alignment and context, and drop or replace MOP. Changing the method after seeing these results makes CHB-MIT a development set, so a **second, independent dataset is needed for confirmation** (for example the Siena Scalp EEG Database, which is open, or TUSZ, which needs registration). Pre-specify the final model before running it.
- With 23 subjects the paired tests have low power. Report effect sizes with bootstrap confidence intervals and per-subject results, and keep the leakage demonstration as a methodological point.
- Report event metrics with the SzCORE conventions used here, and include the per-subject FA/h distribution, because pooled FA/h is dominated by single subjects.
- Possible gains that stay within the protocol include a temporal model over the window sequence and a nonlinear classifier on the same compact features, each to be evaluated in the same nested LOSO harness.

## 8. Reproducibility

Code is in `code/` (package `morse/`, run scripts, `requirements.txt`), with seed 0 and the steps in `README.md`. One full run of all 27 configurations takes about 2.5 h with 4 processes on this PC. Feature extraction for 983 h of EEG takes about 4 h.
