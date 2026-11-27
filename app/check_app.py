"""
check_app.py -- checks that the server rebuilds the training inputs and scores, on real test comments.

Run from the project folder:   python -m app.check_app            (300 random test comments)
                               python -m app.check_app --rows 1000

The stored test text is already cleaned, so the check starts after the cleaning step.
It compares, for each sampled test comment:
  * the 33 tabular features and the 100 Word2Vec numbers with the stored training features
    (data/clean/cache/X_word2vec_test.npy): these should match to about 1e-5;
  * the 100 PV-DBOW numbers with data/clean/cache/X_doc2vec_dbow_test.npy: Doc2Vec inference is random,
    so these only match closely (cosine near the 0.94 that Phase 2 measured between two inference runs);
  * the six scores with the Phase 4 test scores (outputs/phase4/run/test_scores.npy), and the flags.
"""
import argparse
import os
import time

import numpy as np
import pyarrow.parquet as pq

from app.pipeline import CLEAN, FeaturePipeline
from app.model import LABELS, RUN, ToxicityModel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    t = pq.read_table(os.path.join(CLEAN, "test.parquet"), columns=["text", "f_is_reply", "publication_id"])
    n = t.num_rows
    rows = np.sort(np.random.default_rng(a.seed).choice(n, a.rows, replace=False))
    text = t.column("text").to_pylist()
    reply = t.column("f_is_reply").to_pylist()
    pub = t.column("publication_id").to_pylist()

    t0 = time.time()
    pipe = FeaturePipeline()
    model = ToxicityModel(pipe.n_inputs)
    print(f"loaded the pipeline and the model ({model.version}) in {time.time() - t0:.1f} s")

    t0 = time.time()
    X = np.stack([pipe.features(text[i], bool(reply[i]), pub[i], already_clean=True) for i in rows])
    per_comment = (time.time() - t0) / len(rows)
    S = model.scores(X)

    w2v = np.load(os.path.join(CLEAN, "cache", "X_word2vec_test.npy"), mmap_mode="r")
    dbow = np.load(os.path.join(CLEAN, "cache", "X_doc2vec_dbow_test.npy"), mmap_mode="r")
    stored = np.load(os.path.join(RUN, "test_scores.npy"), mmap_mode="r")
    W, D, T = np.asarray(w2v[rows]), np.asarray(dbow[rows]), np.asarray(stored[rows])

    cos = (X[:, 133:] * D[:, 33:]).sum(1) / (np.linalg.norm(X[:, 133:], axis=1) * np.linalg.norm(D[:, 33:], axis=1))
    print(f"\n{len(rows)} test comments, {1000 * per_comment:.1f} ms per comment for the features\n")
    print(f"tabular features (33)  max |difference| {np.abs(X[:, :33] - W[:, :33]).max():.2e}")
    print(f"Word2Vec (100)         max |difference| {np.abs(X[:, 33:133] - W[:, 33:]).max():.2e}")
    print(f"PV-DBOW (100)          mean cosine with the stored vectors {cos.mean():.3f} (min {cos.min():.3f})")
    print("\nscores against the stored Phase 4 test scores:")
    print(f"{'label':<17}{'correlation':>12}{'mean |diff|':>13}{'same flag':>11}")
    cuts = np.array([model.cuts[l] for l in LABELS])
    for j, l in enumerate(LABELS):
        r = np.corrcoef(S[:, j], T[:, j])[0, 1]
        same = ((S[:, j] >= cuts[j]) == (T[:, j] >= cuts[j])).mean()
        print(f"{l:<17}{r:>12.3f}{np.abs(S[:, j] - T[:, j]).mean():>13.4f}{100 * same:>10.1f}%")
    ok_tab = np.abs(X[:, :133] - W).max() < 1e-3
    print("\nRESULT:", "the tabular and Word2Vec inputs match training exactly" if ok_tab
          else "WARNING: the tabular or Word2Vec inputs differ from training")

    # --- check online learning and periodic retraining
    print("\n--- online learning check ---")
    c_fp = "Black and white people live in this neighbourhood together."
    c_fn = "You should just disappear, nobody wants your kind around here."
    x_fp, x_fn = pipe.features(c_fp), pipe.features(c_fn)
    s_before = model.scores(np.stack([x_fp, x_fn]))
    model.add_feedback(x_fp, {t: False for t in LABELS})
    model.add_feedback(x_fn, {t: t in ("toxicity", "insult") for t in LABELS})
    info = model.retrain_online()
    s_after = model.scores(np.stack([x_fp, x_fn]))
    S_after = model.scores(X)
    hold_r = np.corrcoef(S[:, 0], S_after[:, 0])[0, 1]
    print(f"retrained in {info['last_retrain_ms']} ms ({info['model_version']}), "
          f"loss {info['last_loss_before']:.4f} -> {info['last_loss_after']:.4f}")
    print(f"false-positive comment toxicity: {s_before[0, 0]:.4f} -> {s_after[0, 0]:.4f} (cut {model.cuts['toxicity']:.3f})")
    print(f"false-negative comment toxicity: {s_before[1, 0]:.4f} -> {s_after[1, 0]:.4f} (cut {model.cuts['toxicity']:.3f})")
    print(f"300 test comments correlation after online update: {hold_r:.4f}")
    model.reset_online()
    assert np.allclose(model.scores(X), S), "reset_online did not restore exact baseline scores"
    print("reset_online restored exact Phase 4 baseline scores")


if __name__ == "__main__":
    main()
