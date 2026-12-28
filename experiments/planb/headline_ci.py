"""
Intervals for the README's headline rows 1, 2 and 4, from the committed outputs (no GPU, about a minute).

    uv run python -m experiments.planb.headline_ci

Row 3 (the controlled sweep) has its own: `eval_compare --from-jsonl --bootstrap`.
Every delta is published model minus original, paired, on the clips both models scored; clips are resampled.
The test set has two speakers, so row 1 is also given per speaker: an interval over clips says nothing about new voices.
"""

import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from experiments import config as cfg
from experiments.planb.stats import paired_delta_ci

RES = cfg.RESULTS_DIR
N_BOOT = 2000


def rows(path):
    with open(RES / path) as fh:
        return [json.loads(line) for line in fh]


def voicebank():
    new = pd.DataFrame(rows("planb/open_voicebank.jsonl"))[["id", "mos"]].rename(columns={"mos": "new"})
    old = pd.DataFrame([r for r in rows("voicebank_sqa.jsonl") if r["kind"] == "noisy"])[["id", "snr_db", "mos"]]
    df = new.merge(old.rename(columns={"mos": "old"}), on="id")
    return df.merge(pd.read_csv(RES / "objective_metrics.csv"), on="id").merge(pd.read_csv(RES / "nisqa.csv"), on="id")


def show(name, d, col):
    r = paired_delta_ci(d[col], d.old, d.new, cluster=d.id, n_boot=N_BOOT)
    print(f"  {name:22} {r['rho_a']:+.2f} -> {r['rho_b']:+.2f}   delta {r['delta']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]   n={r['n']}")


def enhancement():
    df = pd.DataFrame(rows("planb/open_enhancement.jsonl"))
    df = df[df.kind != "clean"].pivot(index="id", columns="kind")
    df = df[df["mos_orig"].notna().all(axis=1)]
    gain = {c: (df[c]["enhanced"] - df[c]["noisy"]).to_numpy(float) for c in ("pesq", "mos_orig", "mos_v3")}  # mos_v3: the column's old name
    q, old, new = gain["pesq"], gain["mos_orig"], gain["mos_v3"]
    rng = np.random.default_rng(0)
    draws = rng.integers(len(q), size=(N_BOOT, len(q)))

    def ci(f):
        lo, hi = np.nanpercentile([f(i) for i in draws], [2.5, 97.5])
        return f"[{lo:+.2f}, {hi:+.2f}]"

    print(f"  MOS gain               {old.mean():+.2f} -> {new.mean():+.2f}   delta {new.mean() - old.mean():+.2f} {ci(lambda i: new[i].mean() - old[i].mean())}   n={len(q)}")
    print(f"  rho(MOS gain, PESQ gain) of the published model: {spearmanr(q, new)[0]:+.2f} {ci(lambda i: spearmanr(q[i], new[i])[0])}")


if __name__ == "__main__":
    df = voicebank()
    print("Row 1: rho(MOS, SNR) on VoiceBank-DEMAND test")
    for name, prefix in (("both speakers", "p"), ("speaker p232", "p232"), ("speaker p257", "p257")):
        show(name, df[df.id.str.startswith(prefix)], "snr_db")
    print("Row 2: rho(MOS, metric), same clips")
    for name, col in (("PESQ", "pesq"), ("NISQA", "nisqa_mos"), ("DNSMOS P.808", "dnsmos_p808"), ("DNSMOS OVRL", "dnsmos_ovrl")):
        show(name, df, col)
    print("Row 4: a denoiser is applied, does the MOS rise?")
    enhancement()
