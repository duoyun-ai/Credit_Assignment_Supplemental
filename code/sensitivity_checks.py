"""Checks and sensitivity analyses reported in Sections III-F and IV-D (version 2, 6 Dec 2026).

Usage: python sensitivity_checks.py path/to/t15_copyTask.pkl [--out results]
Writes results/sensitivity.txt. Uses the same loading, scoring and permutation test as
t15_prior_contribution.py (1,000,000 permutations, seed 0).
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from t15_prior_contribution import load_pkl, trial_table, spearman_perm

# Phoneme order of the decoder's output layer, as in the release (nejm_b2txt_utils/general_utils.py)
LOGIT_PHONE_DEF = ['BLANK', 'SIL', 'AA', 'AE', 'AH', 'AO', 'AW', 'AY', 'B', 'CH', 'D', 'DH', 'EH', 'ER',
                   'EY', 'F', 'G', 'HH', 'IH', 'IY', 'JH', 'K', 'L', 'M', 'N', 'NG', 'OW', 'OY', 'P', 'R',
                   'S', 'SH', 'T', 'TH', 'UH', 'UW', 'V', 'W', 'Y', 'Z', 'ZH']


def argmax_decode(logits):
    """The release's rule: argmax per frame, merge repeats, drop blanks, merge repeats again."""
    a = np.argmax(logits, axis=1)
    a = a[np.r_[True, a[1:] != a[:-1]]]
    ph = [LOGIT_PHONE_DEF[k] for k in a if k != 0]
    return [ph[0]] + [ph[i] for i in range(1, len(ph)) if ph[i] != ph[i - 1]] if ph else []


def per_session(rows):
    out = {}
    for d in sorted({r["day"] for r in rows}):
        t = [r for r in rows if r["day"] == d]
        n = sum(r["n_ph"] for r in t)
        er = sum(r["e_raw"] for r in t)
        el = sum(r["e_lm"] for r in t)
        out[d] = dict(trials=len(t), n=n, er=er, el=el, per_raw=er / n, delta=(er - el) / n,
                      share=(er - el) / er, length=n / len(t))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pkl")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dat = load_pkl(args.pkl)
    lines = []
    say = lambda s="": (print(s), lines.append(s))

    # 1. The stored raw output is the argmax decoding of the stored logits
    same = sum(argmax_decode(dat["decoded_logits"][i]) == list(dat["decoded_phonemes_raw"][i])
               for i in range(len(dat["cue_sentence"])))
    say(f"Raw phoneme output identical to argmax decoding of stored logits: {same}/{len(dat['cue_sentence'])} trials")

    rows = trial_table(dat)
    big = [r for r in rows if r["vocab"] == 125000]
    S = per_session(big)
    days = np.array(sorted(S))
    get = lambda k: np.array([S[d][k] for d in days])

    # 2. Trials in which the prior added errors (why the share is a net share)
    added = sum(r["e_lm"] > r["e_raw"] for r in big)
    say(f"125,000-word trials where the prior added phoneme errors: {added}/{len(big)}; "
        f"unchanged: {sum(r['e_lm'] == r['e_raw'] for r in big)}; reduced: {sum(r['e_lm'] < r['e_raw'] for r in big)}")
    say(f"Raw phoneme errors {sum(r['e_raw'] for r in big)}, after the prior {sum(r['e_lm'] for r in big)}")

    # 3. Trends (Spearman rho, two-sided permutation p, 1,000,000 permutations)
    say("\nTrend tests, 125,000-word sessions")
    tests = [
        ("share removed vs day", days, get("share")),
        ("PER_raw vs day", days, get("per_raw")),
        ("share removed vs PER_raw", get("per_raw"), get("share")),
        ("absolute reduction Delta vs day", days, get("delta")),
        ("mean cued-sentence length (phonemes) vs day", days, get("length")),
        ("share removed vs day, day 27 excluded", days[days != 27], get("share")[days != 27]),
        ("share removed vs day, days <= 95 only", days[days <= 95], get("share")[days <= 95]),
    ]
    rows_ns = [r for r in trial_table(dat, keep_sil=False) if r["vocab"] == 125000]
    Sn = per_session(rows_ns)
    tests.append(("share removed vs day, SIL removed", days, np.array([Sn[d]["share"] for d in days])))
    for name, x, y in tests:
        rho, p, n = spearman_perm(x, y)
        say(f"{name}: rho = {rho:.3f}, p = {p:.5f}, n = {n} sessions")
    shn = np.array([Sn[d]["share"] for d in days])
    say(f"SIL removed: median share {100*np.median(shn):.1f}%, range {100*shn.min():.1f}-{100*shn.max():.1f}%")

    say("\nPer session: day, trials, mean cued-sentence length (phonemes), absolute reduction Delta (%)")
    for d in days:
        say(f"{d:4d} {S[d]['trials']:4d} {S[d]['length']:6.1f} {100*S[d]['delta']:6.2f}")

    # 4. 50-word sessions: error counts behind the shares
    say("\n50-word sessions: day, trials, raw PER (%), raw errors, errors after prior, share removed (%)")
    small = per_session([r for r in rows if r["vocab"] == 50])
    for d, s in small.items():
        say(f"{d:4d} {s['trials']:4d} {100*s['per_raw']:5.2f} {s['er']:4d} {s['el']:4d} {100*s['share']:6.1f}")

    with open(os.path.join(args.out, "sensitivity.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()