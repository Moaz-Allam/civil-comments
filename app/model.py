"""
model.py -- the final Phase 4 model: 6 labels x 5 seeds = 30 small networks, scores averaged per label.

The network class is the one in phase4/mlp_search.py (same layer names, so the saved weights load as they are).
Weights:  outputs/phase4/run/models/mlp_seed{0-4}_{label index}.pt
Setting and per-label cuts:  outputs/phase4/run/final.json
"""
import hashlib
import json
import os

import numpy as np
import torch
from torch import nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN = os.path.join(ROOT, "outputs", "phase4", "run")
LABELS = ["toxicity", "insult", "identity_attack", "obscene", "threat", "sexual_explicit"]   # weight-file order
ACT = {"relu": nn.ReLU, "leaky_relu": nn.LeakyReLU, "tanh": nn.Tanh, "sigmoid": nn.Sigmoid}


class MLP(nn.Module):
    """Same structure as phase4/mlp_search.py: hidden blocks (linear, activation, dropout) and a linear head."""

    def __init__(self, n_in, hidden, n_out, activation, dropout):
        super().__init__()
        layers, d = [], n_in
        for h in hidden:
            layers += [nn.Linear(d, h), ACT[activation](), nn.Dropout(dropout)]
            d = h
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(d, n_out)

    def forward(self, x):
        return self.head(self.body(x))


class ToxicityModel:
    def __init__(self, n_inputs=233):
        path = os.path.join(RUN, "final.json")
        raw = open(path, "rb").read()
        final = json.loads(raw)
        s = final["setting"]
        if s.get("outputs") != "separate":
            raise ValueError("final.json describes a joint network; this server expects six separate networks")
        self.cuts = {t: float(final["cuts"][t]) for t in LABELS}
        self.seeds = int(final["seeds"])
        # the version names the trained model: a short fingerprint of final.json
        self.version = f"phase4-mlp-{len(LABELS)}x{self.seeds}-{hashlib.sha256(raw).hexdigest()[:8]}"
        self.nets = []                         # nets[label][seed]
        for l, _ in enumerate(LABELS):
            per_label = []
            for seed in range(self.seeds):
                net = MLP(n_inputs, s["hidden"], 1, s["activation"], s["dropout"])
                state = torch.load(os.path.join(RUN, "models", f"mlp_seed{seed}_{l}.pt"), map_location="cpu")
                net.load_state_dict(state)
                net.eval()                     # evaluation mode: dropout off
                per_label.append(net)
            self.nets.append(per_label)

    def scores(self, X: np.ndarray) -> np.ndarray:
        """X: (n, 233) inputs -> (n, 6) scores, each the mean of the label's five networks."""
        x = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
        out = np.zeros((len(X), len(LABELS)), dtype=np.float32)
        with torch.inference_mode():           # no gradients (per call: the server answers on several threads)
            for l, per_label in enumerate(self.nets):
                out[:, l] = np.mean([torch.sigmoid(net(x))[:, 0].numpy() for net in per_label], axis=0)
        return out

    def flags(self, scores: np.ndarray) -> np.ndarray:
        cuts = np.array([self.cuts[t] for t in LABELS], dtype=np.float32)
        return scores >= cuts
