"""
collect_and_figures.py -- runs the Phase 5 verification and online-learning benchmarks, writes
app/report/out/numbers.json, and draws the Phase 5 report figures in app/report/figures/.

Run from the project root:
    python app/report/collect_and_figures.py
"""
import csv
import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

from app.model import LABELS, RUN, ToxicityModel  # noqa: E402
from app.pipeline import CLEAN, FeaturePipeline   # noqa: E402

OUT_DIR = os.path.join(HERE, "out")
FIG_DIR = os.path.join(HERE, "figures")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

BLUE, ORANGE, GREEN, GREY = "#2a78d6", "#eb6834", "#3a9a5b", "#8a8984"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#eceae6"
FILL = {"grey": "#f4f3f0", "blue": "#e7f0fa", "orange": "#f8ece7", "green": "#e9f4ec", "white": "white"}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.2,
    "axes.edgecolor": "#c9c8c4", "axes.linewidth": 0.6,
    "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "figure.facecolor": "white", "axes.facecolor": "white",
})


def tidy(ax, grid="both"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(os.path.join(FIG_DIR, name), dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("wrote", name)


def main():
    t0 = time.time()
    pipe = FeaturePipeline()
    model = ToxicityModel(pipe.n_inputs)
    load_sec = time.time() - t0

    final = json.load(open(os.path.join(RUN, "final.json"), encoding="utf8"))

    # 1. Pipeline parity check on 300 random test comments
    t = pq.read_table(os.path.join(CLEAN, "test.parquet"), columns=["text", "f_is_reply", "publication_id"])
    rows = np.sort(np.random.default_rng(0).choice(t.num_rows, 300, replace=False))
    text = t.column("text").to_pylist()
    reply = t.column("f_is_reply").to_pylist()
    pub = t.column("publication_id").to_pylist()

    t_feat0 = time.time()
    X = np.stack([pipe.features(text[i], bool(reply[i]), pub[i], already_clean=True) for i in rows])
    feat_ms = 1000.0 * (time.time() - t_feat0) / len(rows)

    t_sc0 = time.time()
    S = model.scores(X)
    score_ms = 1000.0 * (time.time() - t_sc0) / len(rows)

    w2v = np.load(os.path.join(CLEAN, "cache", "X_word2vec_test.npy"), mmap_mode="r")
    dbow = np.load(os.path.join(CLEAN, "cache", "X_doc2vec_dbow_test.npy"), mmap_mode="r")
    stored = np.load(os.path.join(RUN, "test_scores.npy"), mmap_mode="r")
    W, D, T = np.asarray(w2v[rows]), np.asarray(dbow[rows]), np.asarray(stored[rows])

    cos = (X[:, 133:] * D[:, 33:]).sum(1) / (np.linalg.norm(X[:, 133:], axis=1) * np.linalg.norm(D[:, 33:], axis=1))
    tab_max_diff = float(np.abs(X[:, :33] - W[:, :33]).max())
    w2v_max_diff = float(np.abs(X[:, 33:133] - W[:, 33:]).max())
    dbow_cos_mean = float(cos.mean())
    dbow_cos_min = float(cos.min())

    parity_labels = {}
    cuts = np.array([model.cuts[l] for l in LABELS])
    for j, l in enumerate(LABELS):
        r = float(np.corrcoef(S[:, j], T[:, j])[0, 1])
        mad = float(np.abs(S[:, j] - T[:, j]).mean())
        same = float(((S[:, j] >= cuts[j]) == (T[:, j] >= cuts[j])).mean())
        parity_labels[l] = {"corr": r, "mean_abs_diff": mad, "same_flag": same}

    # 2. Sample comments CSV check
    sample_rows = []
    with open(os.path.join(ROOT, "app", "examples", "sample_comments.csv"), encoding="utf8") as f:
        for row in csv.DictReader(f):
            is_rep = row["is_reply"].strip().lower() == "true"
            pub_val = row["publication"].strip() or None
            x_row = pipe.features(row["text"], is_rep, pub_val)
            sc = model.scores(x_row[None, :])[0]
            fl = model.flags(sc)
            sample_rows.append({
                "text": row["text"],
                "is_reply": is_rep,
                "scores": {l: float(sc[j]) for j, l in enumerate(LABELS)},
                "flagged": [l for j, l in enumerate(LABELS) if fl[j]],
            })

    # 3. Online learning & periodic retraining evaluation
    c_fp = "Black and white people live in this neighbourhood together."
    c_fn = "You should just disappear, nobody wants your kind around here."
    x_fp, x_fn = pipe.features(c_fp), pipe.features(c_fn)
    X_fb = np.stack([x_fp, x_fn])
    Y_fb = np.array([
        [0, 0, 0, 0, 0, 0],
        [1, 1, 0, 0, 0, 0],
    ], dtype=np.float32)

    # Record trajectory over steps 0..15
    traj_steps = list(range(0, 16))
    traj_fp_tox, traj_fn_tox, traj_fn_ins, traj_loss, traj_test_corr = [], [], [], [], []
    for st in traj_steps:
        model.reset_online()
        model.add_feedback(x_fp, {t: False for t in LABELS})
        model.add_feedback(x_fn, {t: t in ("toxicity", "insult") for t in LABELS})
        if st > 0:
            model.retrain_online(lr=2e-3, steps=st, l2_anchor=10.0)
        s_cur = np.clip(model.scores(X_fb), 1e-6, 1.0 - 1e-6)
        loss_cur = float(F.binary_cross_entropy(torch.from_numpy(s_cur), torch.from_numpy(Y_fb)))
        S_cur = model.scores(X)
        corr_cur = float(np.corrcoef(S[:, 0], S_cur[:, 0])[0, 1])
        traj_fp_tox.append(float(s_cur[0, 0]))
        traj_fn_tox.append(float(s_cur[1, 0]))
        traj_fn_ins.append(float(s_cur[1, 1]))
        traj_loss.append(loss_cur)
        traj_test_corr.append(corr_cur)

    # Compare L2 anchor values at steps=12
    anchor_table = []
    for lam in [0.0, 1.0, 5.0, 10.0, 25.0]:
        model.reset_online()
        model.add_feedback(x_fp, {t: False for t in LABELS})
        model.add_feedback(x_fn, {t: t in ("toxicity", "insult") for t in LABELS})
        info = model.retrain_online(lr=2e-3, steps=12, l2_anchor=lam)
        s_cur = model.scores(X_fb)
        S_cur = model.scores(X)
        corr_cur = float(np.corrcoef(S[:, 0], S_cur[:, 0])[0, 1])
        same_cur = float(((S[:, 0] >= model.cuts["toxicity"]) == (S_cur[:, 0] >= model.cuts["toxicity"])).mean())
        anchor_table.append({
            "l2_anchor": lam,
            "loss_before": info["last_loss_before"],
            "loss_after": info["last_loss_after"],
            "fp_tox": float(s_cur[0, 0]),
            "fn_tox": float(s_cur[1, 0]),
            "fn_ins": float(s_cur[1, 1]),
            "test_corr": corr_cur,
            "test_same_flag": same_cur,
            "retrain_ms": info["last_retrain_ms"],
        })

    model.reset_online()
    model.add_feedback(x_fp, {t: False for t in LABELS})
    model.add_feedback(x_fn, {t: t in ("toxicity", "insult") for t in LABELS})
    online_default = model.retrain_online(lr=2e-3, steps=12, l2_anchor=10.0)
    s_after_default = model.scores(X_fb)
    S_after_default = model.scores(X)
    default_test_corr = float(np.corrcoef(S[:, 0], S_after_default[:, 0])[0, 1])
    default_test_same = float(((S[:, 0] >= model.cuts["toxicity"]) == (S_after_default[:, 0] >= model.cuts["toxicity"])).mean())
    model.reset_online()

    numbers = {
        "model_version": model.version,
        "load_seconds": round(load_sec, 2),
        "n_inputs": pipe.n_inputs,
        "n_tabular": len(pipe.columns),
        "n_w2v": pipe.w2v.vector_size,
        "n_d2v": pipe.d2v.vector_size,
        "n_publications": len(pipe.publications),
        "cuts": model.cuts,
        "final_test": final["test"],
        "parity": {
            "rows": len(rows),
            "feat_ms_per_comment": round(feat_ms, 2),
            "score_ms_per_comment": round(score_ms, 3),
            "total_ms_per_comment": round(feat_ms + score_ms, 2),
            "tab_max_diff": tab_max_diff,
            "w2v_max_diff": w2v_max_diff,
            "dbow_cos_mean": round(dbow_cos_mean, 4),
            "dbow_cos_min": round(dbow_cos_min, 4),
            "labels": parity_labels,
        },
        "sample_comments": sample_rows,
        "online": {
            "fp_comment": c_fp,
            "fn_comment": c_fn,
            "fp_tox_before": traj_fp_tox[0],
            "fp_tox_after": float(s_after_default[0, 0]),
            "fn_tox_before": traj_fn_tox[0],
            "fn_tox_after": float(s_after_default[1, 0]),
            "fn_ins_before": traj_fn_ins[0],
            "fn_ins_after": float(s_after_default[1, 1]),
            "loss_before": online_default["last_loss_before"],
            "loss_after": online_default["last_loss_after"],
            "retrain_ms": online_default["last_retrain_ms"],
            "test_corr": round(default_test_corr, 4),
            "test_same_flag": round(default_test_same, 4),
            "trajectory": {
                "steps": traj_steps,
                "fp_tox": traj_fp_tox,
                "fn_tox": traj_fn_tox,
                "fn_ins": traj_fn_ins,
                "loss": traj_loss,
                "test_corr": traj_test_corr,
            },
            "anchor_table": anchor_table,
        },
    }
    with open(os.path.join(OUT_DIR, "numbers.json"), "w", encoding="utf8") as f:
        json.dump(numbers, f, indent=2)
    print("wrote app/report/out/numbers.json")

    # ---------------------------------------------------------------- Fig 1: architecture with online loop
    fig, ax = plt.subplots(figsize=(6.9, 3.35))
    ax.set_xlim(0, 13.8)
    ax.set_ylim(0, 6.7)
    ax.axis("off")

    def box(x, y, w, h, text, fill="white", edge=GREY, size=5.7, weight="normal"):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    facecolor=FILL[fill], edgecolor=edge, linewidth=0.85))
        ax.text(x, y, text, ha="center", va="center", fontsize=size, color=INK, fontweight=weight, linespacing=1.28)

    def frame(x0, y0, x1, y1, title, edge):
        ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    facecolor="none", edgecolor=edge, linewidth=0.95, linestyle=(0, (4, 2))))
        ax.text(x0 + 0.18, y1 - 0.24, title, ha="left", va="center", fontsize=6.9, color=edge, fontweight="bold")

    def arr(x0, y0, x1, y1, text=None, tx=None, ty=None, color=GREY):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=0.85, shrinkA=0, shrinkB=0, mutation_scale=7.5))
        if text:
            ax.text(tx if tx is not None else (x0 + x1) / 2, ty if ty is not None else (y0 + y1) / 2 + 0.16,
                    text, ha="center", va="center", fontsize=5.4, color=MUTED)

    frame(0.1, 0.2, 4.0, 6.45, "WEB CLIENT (app/static/)", BLUE)
    box(2.05, 5.1, 3.45, 1.1, "Tab 1: Check a comment\ncomment box, reply & pub options,\n6 score bars & cut markers", "blue", BLUE)
    box(2.05, 3.3, 3.45, 1.1, "Tab 2: Moderator queue\npaste or CSV (up to 500 rows),\nsort worst first, Approve / Remove", "blue", BLUE)
    box(2.05, 1.4, 3.45, 1.15, "Online learning controls\nground-truth label checkboxes,\nqueue decisions & countdown bar", "green", GREEN)

    frame(5.2, 0.2, 13.7, 6.45, "FASTAPI MODEL SERVER (app/server.py, pipeline.py, model.py)", ORANGE)
    box(7.0, 5.1, 3.1, 1.1, "HTTP API endpoints\nPOST /predict · GET /health\nPOST /feedback · POST /retrain", "orange", ORANGE)
    box(11.65, 5.1, 3.5, 1.1, "FeaturePipeline (233 inputs)\nclean_text → 33 tabular +\n100 Word2Vec + 100 PV-DBOW", "grey", GREY)
    box(11.65, 3.3, 3.5, 1.1, "ToxicityModel (30 MLPs)\n6 labels × 5 seeds averaged\n+ per-label max-F1 cuts", "blue", BLUE)
    box(7.0, 3.3, 3.1, 1.1, "Saved Phase 4 artefacts\nscalers, Word2Vec, PV-DBOW\n30 .pt weights, final.json", "white", GREY)
    box(7.0, 1.4, 3.1, 1.15, "Feature replay buffer\nstores (x ∈ R²³³, y ∈ {0,1}⁶)\nraw text is never stored", "green", GREEN)
    box(11.65, 1.4, 3.5, 1.15, "Periodic retraining daemon\nevery Δt s: Adam + L2 anchor\nupdates body[3] & head", "green", GREEN)

    arr(3.78, 5.3, 5.45, 5.3, "POST /predict", 4.6, 5.52, BLUE)
    arr(5.45, 4.9, 3.78, 4.9, "scores & flags", 4.6, 4.66, ORANGE)
    arr(3.78, 3.3, 5.45, 4.65, "batch /predict", 4.45, 3.72, BLUE)
    arr(3.78, 1.4, 5.45, 1.4, "POST /feedback", 4.6, 1.64, GREEN)
    arr(8.55, 5.1, 9.9, 5.1, "raw text", 9.22, 5.30)
    arr(11.65, 4.55, 11.65, 3.85, "233 inputs", 12.3, 4.2)
    arr(8.55, 3.3, 9.9, 3.3, "loaded once", 9.22, 3.50)
    arr(10.6, 4.55, 7.9, 1.98, "features x", 9.25, 2.75, GREEN)
    arr(8.55, 1.4, 9.9, 1.4, "(X_fb, Y_fb)", 9.22, 1.62, GREEN)
    arr(11.65, 1.98, 11.65, 2.75, "updated weights\n(+online-rN)", 12.6, 2.36, GREEN)
    save(fig, "fig1_architecture.png")

    # ---------------------------------------------------------------- Fig 2: pipeline parity (300 test rows)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.9, 2.45))
    fig.subplots_adjust(wspace=0.40)
    ax1.scatter(T[:, 0], S[:, 0], s=8, alpha=0.45, color=BLUE, edgecolors="none")
    ax1.plot([0, 1], [0, 1], ls="--", lw=0.8, color=GREY)
    ax1.axvline(model.cuts["toxicity"], ls=":", lw=0.8, color=ORANGE)
    ax1.axhline(model.cuts["toxicity"], ls=":", lw=0.8, color=ORANGE)
    ax1.set_xlim(-0.02, 1.02)
    ax1.set_ylim(-0.02, 1.02)
    ax1.set_xlabel("Stored Phase 4 test score (toxicity)")
    ax1.set_ylabel("Live server score (toxicity)")
    ax1.set_title(f"(a) Toxicity scores on 300 test comments (r = {parity_labels['toxicity']['corr']:.3f})", fontsize=7.0)
    tidy(ax1)

    y_pos = np.arange(len(LABELS))[::-1]
    corrs = [parity_labels[l]["corr"] for l in LABELS]
    sames = [parity_labels[l]["same_flag"] for l in LABELS]
    h = 0.34
    ax2.barh(y_pos + h / 2, corrs, height=h, color=BLUE, label="Score correlation (r)")
    ax2.barh(y_pos - h / 2, sames, height=h, color=GREEN, label="Flag agreement")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([l.replace("_", " ") for l in LABELS])
    ax2.set_xlim(0.85, 1.015)
    ax2.set_ylim(-1.65, len(LABELS) - 0.15)
    ax2.set_xlabel("Agreement with stored Phase 4 test evaluation")
    ax2.set_title("(b) Score correlation and flag agreement per label", fontsize=7.0)
    ax2.legend(frameon=False, ncol=2, fontsize=5.8, loc="lower center")
    tidy(ax2, "x")
    save(fig, "fig2_pipeline_parity.png")

    # ---------------------------------------------------------------- Fig 3: online learning trajectory
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.9, 2.45))
    fig.subplots_adjust(wspace=0.32)
    ax1.plot(traj_steps, traj_fp_tox, marker="o", ms=2.8, lw=1.1, color=BLUE, label="False-positive identity comment (target 0)")
    ax1.plot(traj_steps, traj_fn_tox, marker="s", ms=2.8, lw=1.1, color=ORANGE, label="False-negative hostile comment (target 1)")
    ax1.axhline(model.cuts["toxicity"], ls="--", lw=0.9, color=GREY, label=f"Toxicity decision cut ({model.cuts['toxicity']:.3f})")
    ax1.set_xlabel("Online fine-tuning steps (Adam, lr = 0.002, L2 anchor = 10)")
    ax1.set_ylabel("Predicted toxicity score")
    ax1.set_title("(a) Score adaptation across online retraining steps", fontsize=7.0)
    ax1.legend(frameon=False, fontsize=5.8, loc="upper left")
    tidy(ax1)

    ax2.plot(traj_steps, traj_loss, marker="o", ms=2.8, lw=1.1, color=ORANGE, label="Feedback buffer BCE loss")
    ax2.set_xlabel("Online fine-tuning steps")
    ax2.set_ylabel("Feedback BCE loss", color=ORANGE)
    ax2_r = ax2.twinx()
    ax2_r.plot(traj_steps, traj_test_corr, marker="^", ms=2.8, lw=1.1, color=GREEN, label="300-comment test correlation")
    ax2_r.set_ylabel("Test correlation with base model", color=GREEN)
    ax2_r.set_ylim(0.95, 1.002)
    ax2_r.spines["top"].set_visible(False)
    ax2.set_title("(b) Feedback loss vs. held-out test stability", fontsize=7.0)
    tidy(ax2)
    save(fig, "fig3_online_learning.png")


if __name__ == "__main__":
    main()
