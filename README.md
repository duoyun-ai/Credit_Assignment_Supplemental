# Credit_Assignment_Supplemental
# RQ3: language-prior contribution in public T15 copy-task data

Analysis code and results for Sections III-F and IV-D and Fig. 2 of <Credit Assignment in Speech Brain–Computer Interfaces: A Scoping Review of User, Decoder, and Language-Prior Contributions to Accuracy> (ICMI 2027 submission).

Version 2, 6 December 2026. Each number in Sections III-F and IV-D has been checked against these outputs; see `verification/number_check.csv`.

# What is in this repository

| Folder or file | Contents |
|---|---|
| `data/DATA_SOURCE.md` | Where to download the input data file, and its SHA-256 checksum. The data file itself is not included (see Data). |
| `code/t15_prior_contribution.py` | Main analysis: per-trial phoneme edit distances, per-session PER_raw, PER_LP, Δ, share removed, bootstrap CIs, WER, trend tests. |
| `code/sensitivity_checks.py` | Sensitivity analyses and checks reported in Sections III-F and IV-D. |
| `code/make_fig2.py` | Draws Fig. 2 from `results/per_session.csv`. |
| `code/requirements.txt` | Package versions used for this run. |
| `results/` | All outputs of the analysis. |
| `results_paper/Fig2_T15_prior_contribution.*` | Fig. 2 exactly as submitted with the manuscript. |
| `verification/number_check.csv` | Every number in Sections III-F and IV-D: the value in the text, the recomputed value, and the file it comes from. All 31 match. |
| `verification/official_notebook_comparison.csv` | Our PER_raw and WER against the values printed by the release's own notebook (`analyses/figure_2.ipynb`), for all 16 sessions. All 16 match to two decimals. |
| `verification/VERIFICATION_LOG.md` | What was checked, how, and what changed. |
| `manuscript_text/` | The verified text of Sections III-F and IV-D, the Fig. 2 caption and Section V-C, and a diff against the earlier version. |

# Data

The input file, `t15_copyTask.pkl` (57.8 MB), is not included in this repository. Download it from Dryad (N. S. Card et al., "Data for: An accurate and rapidly calibrating speech neuroprosthesis," doi: 10.5061/dryad.dncjsxm85), put it in `data/`, and check that its SHA-256 checksum matches the value in `data/DATA_SOURCE.md`:

- macOS or Linux: `shasum -a 256 data/t15_copyTask.pkl`
- Windows PowerShell: `Get-FileHash data\t15_copyTask.pkl -Algorithm SHA256`

# What the data are

`t15_copyTask.pkl` holds the outputs of the online copy task in Card et al. (2024), released so that their Fig. 2 can be reproduced. Participant T15, a man with ALS, attempted to say cued sentences while a speech neuroprosthesis decoded them in real time.

- 1,718 trials from 16 sessions (post-implant days 25–244): 1,628 trials in 14 sessions with the 125,000-word vocabulary and 90 trials in 2 sessions with the 50-word vocabulary.
- For each trial: the cued sentence and its phonemes; the decoder's raw phoneme output before the language prior (the argmax decoding of the stored logits); the final decoded sentence after the language prior; and that sentence's phonemes. Also stored: post-implant day, vocabulary size, speech duration and the decoder's logits.
- The file holds decoder outputs, not neural recordings. The neural recordings (45 sessions, 10,948 sentences, up to day 636) are a separate 11 GB archive and are not used here.
- The gap between days 95 and 223 in Fig. 2: the neural archive has copy-task recordings on 11 days within it (days 97–165), but no decoder outputs from those days were released; the archive has no copy-task recordings from days 166–222.

Terms: “LM” (language model) means the n-gram model and the LLM (OPT-6.7B); “language prior (LP)” means the vocabulary plus these LMs. PER_LP and `e_lp` are measured after the whole language prior.

The analysis compares the same trials, scored in the same unit (phonemes), before and after the language prior, that is, the vocabulary, the n-gram search and the LLM rescoring taken together:

- PER_raw = phoneme edit distance (cued phonemes vs raw output) / number of cued phonemes
- PER_LP = phoneme edit distance (cued phonemes vs phonemes of the final sentence) / number of cued phonemes. LP stands for the language prior: the vocabulary together with the language models (LMs), here the n-gram search and the LLM rescoring.
- Δ = PER_raw − PER_LP; share removed = Δ / PER_raw (a net share: in 89 of 1,628 trials the prior added errors)

Errors and phoneme counts are summed within each session before dividing.

# How to reproduce

Download the data file first (see Data). Python 3.9 or later. Each step takes seconds.

```bash
pip install -r code/requirements.txt
python code/t15_prior_contribution.py data/t15_copyTask.pkl --out rerun            # main analysis
python code/t15_prior_contribution.py data/t15_copyTask.pkl --no-sil --out rerun   # silence tokens removed
python code/sensitivity_checks.py data/t15_copyTask.pkl --out rerun                
# sensitivity analyses
python code/make_fig2.py rerun/per_session.csv rerun/Fig2_reproduced               
# Fig. 2
```

The scripts use fixed random seeds (seed 0), so the bootstrap CIs and permutation p-values come out the same on every run. To check that your run reproduced these results, compare `rerun/summary.txt`, `rerun/sensitivity.txt` and `rerun/per_session.csv` with the copies in `results/` (for example, `diff rerun/summary.txt results/summary.txt` on macOS or Linux, or `fc rerun\summary.txt results\summary.txt` on Windows).

The pickle is loaded with a restricted unpickler that accepts only NumPy arrays and basic Python types, because a pickle can run code when loaded.

# Output files

| File | Contents |
|---|---|
| `summary.txt`, `summary_nosil.txt` | Median, range and pooled share removed; trends of share and PER_raw with day. |
| `per_session.csv`, `per_session_nosil.csv` | Per session: trials, PER_raw, PER_LP, Δ, share removed (`RelCorr`), 95% CIs, WER. |
| `per_trial.csv`, `per_trial_nosil.csv` | Per trial: day, vocabulary, phoneme count, raw and post-prior phoneme errors, word count and word errors. Every session value can be recomputed from these files alone, without the pickle. |
| `sensitivity.txt` | Argmax check, trials where the prior added errors, all eight trend tests, sentence lengths, 50-word error counts. |
| `Fig2_reproduced.*` | Fig. 2 redrawn from `per_session.csv`; identical in content to `results_paper/`. |
| `quicklook_vocab*.png/pdf` | Quick-look plots made by the main script, one per vocabulary; not the paper's Fig. 2. |
| `results_*.log` | Console output of each run. |

# Methods in brief

- Bootstrap: 95% percentile CIs from 10,000 resamples of trials within a session, keeping each trial's raw and post-prior errors together (paired).
- Trends: Spearman's ρ across sessions, with a two-sided permutation p-value from 1,000,000 permutations (seed 0). The statistic is computed on integer ranks, so ties with the observed value are counted exactly.
- Main analysis: the 14 sessions with the 125,000-word vocabulary. Sensitivity analyses: silence tokens removed; day 27 excluded; sessions up to day 95 only.

# Version history

- Version 1 (1 Dec 2026): permutation p-values from 10,000 permutations.
- Version 2 (6 Dec 2026): PER_LM renamed PER_LP and `e_lm` renamed `e_lp`, because the measure follows the whole language prior (vocabulary plus LMs), not the LMs alone; values unchanged. 1,000,000 permutations, so the third decimal of each p-value is stable; the day-27 exclusion and all checks reported in the text added to `sensitivity_checks.py`; per-trial tables written. Session values, CIs, medians and ranges are unchanged. Three p-values in the text changed in the third decimal (Δ vs day 0.034 → 0.037; without day 27 0.012 → 0.013; up to day 95 0.011 → 0.010); no conclusion changed.

# Sources

- N. S. Card et al., "An accurate and rapidly calibrating speech neuroprosthesis," *N. Engl. J. Med.*, vol. 391, no. 7, pp. 609–618, 2024, doi: 10.1056/NEJMoa2314132.
- N. S. Card et al., "Data for: An accurate and rapidly calibrating speech neuroprosthesis," Dryad, 2025, doi: 10.5061/dryad.dncjsxm85.
- Neuroprosthetics Lab, "nejm-brain-to-text," GitHub repository, commit 980a5b7, https://github.com/Neuroprosthetics-Lab/nejm-brain-to-text.
