"""
model.py -- the final Phase 4 model: 6 labels x 5 seeds = 30 small networks, scores averaged per label.

The network class is the one in phase4/mlp_search.py (same layer names, so the saved weights load as they are).
Weights:  outputs/phase4/run/models/mlp_seed{0-4}_{label index}.pt
Setting and per-label cuts:  outputs/phase4/run/final.json
"""
import hashlib
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN = os.path.join(ROOT, "outputs", "phase4", "run")
LABELS = ["toxicity", "insult", "identity_attack", "obscene", "threat", "sexual_explicit"]   # weight-file order
ACT = {"relu": nn.ReLU, "leaky_relu": nn.LeakyReLU, "tanh": nn.Tanh, "sigmoid": nn.Sigmoid}
MAX_FEEDBACK_BUFFER = 2048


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
        self.base_version = f"phase4-mlp-{len(LABELS)}x{self.seeds}-{hashlib.sha256(raw).hexdigest()[:8]}"
        self.version = self.base_version
        self.nets = []                         # nets[label][seed]
        self._base_states = []                 # pretrained Phase 4 weights for L2-anchored online learning
        for l, _ in enumerate(LABELS):
            per_label = []
            per_label_base = []
            for seed in range(self.seeds):
                net = MLP(n_inputs, s["hidden"], 1, s["activation"], s["dropout"])
                state = torch.load(os.path.join(RUN, "models", f"mlp_seed{seed}_{l}.pt"), map_location="cpu")
                net.load_state_dict(state)
                net.eval()                     # evaluation mode: dropout off
                per_label.append(net)
                per_label_base.append({k: v.detach().clone() for k, v in state.items()})
            self.nets.append(per_label)
            self._base_states.append(per_label_base)

        # warm up PyTorch's Adam optimizer once at start-up so online retraining has no lazy-import delay
        _dummy = nn.Parameter(torch.zeros(1))
        torch.optim.Adam([_dummy], lr=1e-3)

        # online learning state (stores only 233-d feature vectors and 6 binary targets, never raw comment text)
        self.feedback_X: list[np.ndarray] = []
        self.feedback_Y: list[np.ndarray] = []
        self.pending_samples = 0
        self.retrain_rounds = 0
        self.last_retrain_ms: float | None = None
        self.last_retrain_time: str | None = None
        self.last_loss_before: float | None = None
        self.last_loss_after: float | None = None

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

    def add_feedback(self, x: np.ndarray, labels: dict[str, bool]) -> dict:
        """Add one ground-truth feedback sample (233 inputs + 6 binary labels) to the online replay buffer."""
        y = np.array([1.0 if bool(labels.get(t, False)) else 0.0 for t in LABELS], dtype=np.float32)
        self.feedback_X.append(np.ascontiguousarray(x, dtype=np.float32))
        self.feedback_Y.append(y)
        if len(self.feedback_X) > MAX_FEEDBACK_BUFFER:
            self.feedback_X.pop(0)
            self.feedback_Y.pop(0)
        self.pending_samples += 1
        return self.online_status()

    def retrain_online(self, lr: float = 2e-3, steps: int = 12, l2_anchor: float = 10.0) -> dict:
        """Fine-tune the upper hidden block and output head of all 30 networks on the feedback buffer,
        anchored to the pretrained Phase 4 weights via L2 proximal regularisation to prevent catastrophic forgetting."""
        if not self.feedback_X:
            return {**self.online_status(), "retrained": False}
        t0 = time.time()
        X = np.stack(self.feedback_X).astype(np.float32)
        Y = np.stack(self.feedback_Y).astype(np.float32)
        x_t = torch.from_numpy(X)
        y_t = torch.from_numpy(Y)

        s_before = np.clip(self.scores(X), 1e-6, 1.0 - 1e-6)
        loss_before = float(F.binary_cross_entropy(torch.from_numpy(s_before), y_t))

        n_thr = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            for l, per_label in enumerate(self.nets):
                yl = y_t[:, l:l + 1]
                for seed, net in enumerate(per_label):
                    base_sd = self._base_states[l][seed]
                    net.load_state_dict(base_sd)
                    net.eval()
                    with torch.no_grad():
                        h0 = net.body[:3](x_t)     # frozen first hidden block (233 -> 256 -> ReLU)
                    w3_0, b3_0 = base_sd["body.3.weight"], base_sd["body.3.bias"]
                    wh_0, bh_0 = base_sd["head.weight"], base_sd["head.bias"]
                    params = list(net.body[3].parameters()) + list(net.head.parameters())
                    opt = torch.optim.Adam(params, lr=lr)
                    for _ in range(steps):
                        logits = net.head(net.body[3:](h0))
                        bce = F.binary_cross_entropy_with_logits(logits, yl)
                        anchor = (
                            (net.body[3].weight - w3_0).pow(2).sum()
                            + (net.body[3].bias - b3_0).pow(2).sum()
                            + (net.head.weight - wh_0).pow(2).sum()
                            + (net.head.bias - bh_0).pow(2).sum()
                        )
                        loss = bce + 0.5 * l2_anchor * anchor / len(x_t)
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
        finally:
            torch.set_num_threads(n_thr)

        s_after = np.clip(self.scores(X), 1e-6, 1.0 - 1e-6)
        loss_after = float(F.binary_cross_entropy(torch.from_numpy(s_after), y_t))

        self.retrain_rounds += 1
        self.pending_samples = 0
        self.version = f"{self.base_version}+online-r{self.retrain_rounds}"
        self.last_retrain_ms = round(1000 * (time.time() - t0), 1)
        self.last_retrain_time = time.strftime("%H:%M:%S")
        self.last_loss_before = round(loss_before, 4)
        self.last_loss_after = round(loss_after, 4)
        return {**self.online_status(), "retrained": True}

    def reset_online(self) -> dict:
        """Restore all 30 networks to their exact Phase 4 baseline weights and clear the online buffer."""
        for l, per_label in enumerate(self.nets):
            for seed, net in enumerate(per_label):
                net.load_state_dict(self._base_states[l][seed])
                net.eval()
        self.feedback_X.clear()
        self.feedback_Y.clear()
        self.pending_samples = 0
        self.retrain_rounds = 0
        self.version = self.base_version
        self.last_retrain_ms = None
        self.last_retrain_time = None
        self.last_loss_before = None
        self.last_loss_after = None
        return self.online_status()

    def online_status(self) -> dict:
        return {
            "model_version": self.version,
            "base_version": self.base_version,
            "pending_samples": self.pending_samples,
            "total_samples": len(self.feedback_X),
            "retrain_rounds": self.retrain_rounds,
            "last_retrain_ms": self.last_retrain_ms,
            "last_retrain_time": self.last_retrain_time,
            "last_loss_before": self.last_loss_before,
            "last_loss_after": self.last_loss_after,
        }
