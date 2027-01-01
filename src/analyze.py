"""Steps 4-6 analysis (no torch needed): vCDR error, baseline threshold, optional classifier, AUC.

  python -m src.analyze              # uses reports/predictions.csv (from src.evaluate)
  python -m src.analyze --gt-only    # expert masks only: how well does the *true* vCDR separate classes?

Rules:
  * "suspect" eyes (PAPILA diagnosis 2) are excluded from AUC / sensitivity / specificity.
  * The threshold is chosen on the validation split only (Youden's J); 0.65 is reported as a reference.
  * The classifier is only adopted if it beats the vCDR baseline AUC on validation.
"""
from __future__ import annotations

import argparse
import json

import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.cdr import vcdr  # noqa: E402
from src.common import load_config  # noqa: E402
from src.metrics import auc, bootstrap_auc_ci, roc_points, sens_spec, youden_threshold  # noqa: E402

FEATURES = ["vcdr", "hcdr", "acdr", "rim_sup", "rim_inf", "rim_horiz", "rim_min"]


class LogReg:
    """L2-regularised logistic regression, gradient descent on standardised features."""

    def __init__(self, l2: float = 1.0, iters: int = 5000, lr: float = 0.1):
        self.l2, self.iters, self.lr = l2, iters, lr

    def fit(self, X, y):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-8
        Z = (X - self.mu) / self.sd
        n, d = Z.shape
        self.w, self.b = np.zeros(d), 0.0
        for _ in range(self.iters):
            p = 1 / (1 + np.exp(-(Z @ self.w + self.b)))
            g = p - y
            self.w -= self.lr * (Z.T @ g / n + self.l2 * self.w / n)
            self.b -= self.lr * g.mean()
        return self

    def predict_proba(self, X):
        Z = (X - self.mu) / self.sd
        return 1 / (1 + np.exp(-(Z @ self.w + self.b)))


def gt_table(cfg) -> pd.DataFrame:
    df = pd.read_csv(cfg["paths"]["processed"] / "manifest.csv")
    rows = []
    for r in df.itertuples():
        d = cv2.imread(r.disc_mask, cv2.IMREAD_GRAYSCALE) > 127
        c = cv2.imread(r.cup_mask, cv2.IMREAD_GRAYSCALE) > 127
        row = dict(id=r.id, source=r.source, site=r.site, split=r.split, diagnosis=r.diagnosis, label=r.label,
                   vcdr=vcdr(d, c), vcdr_gt=vcdr(d, c), vcdr_raw=vcdr(d, c, "raw"))
        if isinstance(r.disc_mask2, str) and r.disc_mask2:
            d2 = cv2.imread(r.disc_mask2, cv2.IMREAD_GRAYSCALE) > 127
            c2 = cv2.imread(r.cup_mask2, cv2.IMREAD_GRAYSCALE) > 127
            row["vcdr_gt2"] = vcdr(d2, c2)
        rows.append(row)
    return pd.DataFrame(rows)


def screening_block(d: pd.DataFrame, score_col: str, t: float, t_ref: float) -> dict:
    d = d[d.label >= 0]
    y, s = d.label.values, d[score_col].values
    out = dict(n=int(len(d)), n_glaucoma=int(y.sum()), auc=auc(y, s))
    if len(d) >= 10 and 0 < y.sum() < len(y):
        lo, hi = bootstrap_auc_ci(y, s)
        out["auc_ci95"] = [round(lo, 3), round(hi, 3)]
    out["sens_at_t"], out["spec_at_t"] = sens_spec(y, s >= t)
    if score_col == "vcdr":
        out["sens_at_ref"], out["spec_at_ref"] = sens_spec(y, s >= t_ref)
    return out


def groups(df: pd.DataFrame):
    yield "papila_val", df[(df.source == "papila") & (df.split == "val")]
    yield "papila_test", df[(df.source == "papila") & (df.split == "test")]
    ext = df[df.split == "external"]
    if len(ext):
        yield "external_all", ext
        for site, g in ext.groupby("site"):
            yield f"external_{site}", g


def fmt(x, nd=3):
    if isinstance(x, list):
        return f"[{x[0]:.{nd}f}, {x[1]:.{nd}f}]"
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt-only", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    rep = cfg["paths"]["reports"]
    rep.mkdir(parents=True, exist_ok=True)
    t_ref = cfg["screen"]["reference_threshold"]
    tag = "gt" if args.gt_only else "model"
    df = gt_table(cfg) if args.gt_only else pd.read_csv(rep / "predictions.csv")
    res: dict = {"mode": tag}

    # ---- vCDR error
    seg = {}
    for name, g in groups(df):
        e = {}
        if not args.gt_only:
            e["dice_disc"] = float(g.dice_disc.mean())
            e["dice_cup"] = float(g.dice_cup.mean())
            e["vcdr_mae"] = float((g.vcdr - g.vcdr_gt).abs().mean())
        if "vcdr_gt2" in g and g.vcdr_gt2.notna().any():
            e["expert1_vs_expert2_vcdr_mae"] = float((g.vcdr_gt - g.vcdr_gt2).abs().mean())
            if not args.gt_only:
                e["vcdr_mae_vs_expert2"] = float((g.vcdr - g.vcdr_gt2).abs().mean())
        e["n"] = int(len(g))
        seg[name] = e
    res["segmentation"] = seg

    # ---- baseline: threshold on vCDR, picked on validation
    val = df[(df.source == "papila") & (df.split == "val") & (df.label >= 0)]
    t = youden_threshold(val.label.values, val.vcdr.values)
    res["threshold_from_val"] = t
    res["baseline_vcdr"] = {n: screening_block(g, "vcdr", t, t_ref) for n, g in groups(df)}
    if not args.gt_only:
        res["oracle_vcdr_gt"] = {n: {"auc": auc(g[g.label >= 0].label, g[g.label >= 0].vcdr_gt)} for n, g in groups(df)}

    # ---- optional classifier on shape features, trained on train split
    if not args.gt_only and "rim_min" in df:
        tr = df[(df.source == "papila") & (df.split == "train") & (df.label >= 0)]
        clf = LogReg(l2=5.0).fit(tr[FEATURES].values, tr.label.values)
        df["clf_score"] = clf.predict_proba(df[FEATURES].values)
        val = df[(df.source == "papila") & (df.split == "val") & (df.label >= 0)]
        t_clf = youden_threshold(val.label.values, val.clf_score.values)
        val_auc_clf, val_auc_base = auc(val.label, val.clf_score), auc(val.label, val.vcdr)
        res["classifier"] = dict(features=FEATURES, val_auc=val_auc_clf, val_auc_baseline=val_auc_base,
                                 adopted=bool(val_auc_clf > val_auc_base), threshold_from_val=t_clf,
                                 weights=dict(zip(FEATURES, np.round(clf.w, 3).tolist())),
                                 results={n: screening_block(g, "clf_score", t_clf, t_ref) for n, g in groups(df)})
        df.to_csv(rep / "predictions_scored.csv", index=False)

    (rep / f"results_{tag}.json").write_text(json.dumps(res, indent=2, default=float))
    plots(df, rep, tag, t)
    if not args.gt_only:
        pick_overlays(df, rep)
    write_summary(res, rep / f"summary_{tag}.md", t_ref)
    print((rep / f"summary_{tag}.md").read_text(encoding="utf-8"))


def pick_overlays(df, rep):
    """Copy best / median / worst (by cup Dice) overlays for the test and external sets."""
    import shutil
    src_dir, dst = rep / "overlays_all", rep / "overlays"
    dst.mkdir(exist_ok=True)
    for split in ("test", "external"):
        g = df[df.split == split].sort_values("dice_cup").reset_index(drop=True)
        if not len(g):
            continue
        for tag, i in (("worst", 0), ("median", len(g) // 2), ("best", len(g) - 1)):
            r = g.iloc[i]
            f = src_dir / f"{r.id}.png"
            if f.exists():
                shutil.copy(f, dst / f"{split}_{tag}_{r.id}_cupdice{r.dice_cup:.2f}_vcdr{r.vcdr:.2f}_gt{r.vcdr_gt:.2f}.png")


def plots(df, rep, tag, t):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    ax = axes[0]
    for name, g in groups(df):
        if name == "papila_val" or (name.startswith("external_") and name != "external_all"):
            continue
        g = g[g.label >= 0]
        fpr, tpr, _ = roc_points(g.label, g.vcdr)
        ax.plot(fpr, tpr, label=f"{name} vCDR (AUC {auc(g.label, g.vcdr):.3f})")
        if "clf_score" in g:
            fpr, tpr, _ = roc_points(g.label, g.clf_score)
            ax.plot(fpr, tpr, "--", label=f"{name} classifier (AUC {auc(g.label, g.clf_score):.3f})")
    ax.plot([0, 1], [0, 1], "k:", lw=0.8)
    ax.set(xlabel="1 - specificity", ylabel="sensitivity", title="ROC (suspects excluded)")
    ax.legend(fontsize=7)

    ax = axes[1]
    if "vcdr_gt" in df and tag == "model":
        for name, g in groups(df):
            if name in ("papila_test", "external_all"):
                ax.scatter(g.vcdr_gt, g.vcdr, s=10, alpha=0.6, label=name)
        ax.plot([0, 1], [0, 1], "k:", lw=0.8)
        ax.set(xlabel="expert vCDR", ylabel="predicted vCDR", title="vCDR: prediction vs expert 1")
    elif "vcdr_gt2" in df:
        g = df[df.vcdr_gt2.notna()]
        ax.scatter(g.vcdr_gt, g.vcdr_gt2, s=10, alpha=0.6)
        ax.plot([0, 1], [0, 1], "k:", lw=0.8)
        ax.set(xlabel="expert 1 vCDR", ylabel="expert 2 vCDR", title="PAPILA inter-expert agreement")
    ax.legend(fontsize=7) if ax.get_legend_handles_labels()[0] else None

    ax = axes[2]
    data, labels = [], []
    for src in df.source.unique():
        for dg in ("healthy", "suspect", "glaucoma"):
            v = df[(df.source == src) & (df.diagnosis == dg)].vcdr
            if len(v):
                data.append(v.values)
                labels.append(f"{src}\n{dg}")
    ax.boxplot(data)
    ax.set_xticks(range(1, len(labels) + 1), labels, fontsize=7)
    ax.axhline(t, color="r", ls="--", lw=0.8, label=f"val threshold {t:.2f}")
    ax.set(ylabel="vCDR", title="vCDR by diagnosis")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(rep / f"plots_{tag}.png", dpi=130)
    plt.close(fig)


def write_summary(res, path, t_ref):
    L = [f"# Results ({res['mode']})", ""]
    L += ["## Segmentation / vCDR error", "",
          "| group | n | Dice disc | Dice cup | vCDR MAE (vs exp1) | exp1 vs exp2 MAE |", "|---|---|---|---|---|---|"]
    for n, e in res["segmentation"].items():
        L.append(f"| {n} | {e['n']} | {fmt(e.get('dice_disc'))} | {fmt(e.get('dice_cup'))} | "
                 f"{fmt(e.get('vcdr_mae'))} | {fmt(e.get('expert1_vs_expert2_vcdr_mae'))} |")
    t = res["threshold_from_val"]
    L += ["", f"## Baseline: screen = vCDR ≥ t (t = {t:.3f} from validation; reference {t_ref})", "",
          f"| group | n (glaucoma) | AUC | 95% CI | sens@t | spec@t | sens@{t_ref} | spec@{t_ref} |",
          "|---|---|---|---|---|---|---|---|"]
    for n, b in res["baseline_vcdr"].items():
        L.append(f"| {n} | {b['n']} ({b['n_glaucoma']}) | {fmt(b['auc'])} | {fmt(b.get('auc_ci95'))} | "
                 f"{fmt(b['sens_at_t'], 2)} | {fmt(b['spec_at_t'], 2)} | {fmt(b.get('sens_at_ref'), 2)} | "
                 f"{fmt(b.get('spec_at_ref'), 2)} |")
    if "oracle_vcdr_gt" in res:
        L += ["", "Oracle (expert vCDR as the score): " +
              ", ".join(f"{n} AUC {fmt(v['auc'])}" for n, v in res["oracle_vcdr_gt"].items())]
    if "classifier" in res:
        c = res["classifier"]
        L += ["", "## Classifier on shape features", "",
              f"Validation AUC {fmt(c['val_auc'])} vs baseline {fmt(c['val_auc_baseline'])} → "
              f"**{'adopted' if c['adopted'] else 'not adopted (does not beat the baseline)'}**", "",
              "| group | AUC | 95% CI | sens@t | spec@t |", "|---|---|---|---|---|"]
        for n, b in c["results"].items():
            L.append(f"| {n} | {fmt(b['auc'])} | {fmt(b.get('auc_ci95'))} | {fmt(b['sens_at_t'], 2)} | "
                     f"{fmt(b['spec_at_t'], 2)} |")
    L += ["", f"![plots](plots_{res['mode']}.png)", ""]
    path.write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
