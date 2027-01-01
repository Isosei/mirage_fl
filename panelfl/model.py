"""Detector, timing views of the records, local training and scoring."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)
FACTORS = (1.0, 0.5, 0.7, 1.4, 2.0)   # identity first; the others dilate or compress packet timing
TRAIN_VIEWS = (2, 3, 4)               # factors used inside adversarial training; 0.5 is held out for the test


class MLP(nn.Module):
    def __init__(self, d=8, h=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.LayerNorm(h), nn.Linear(h, h), nn.ReLU(), nn.LayerNorm(h), nn.Linear(h, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


_MODEL = MLP()
N_PARAMS = sum(p.numel() for p in _MODEL.parameters())


def init_vector(seed):
    torch.manual_seed(seed)
    return nn.utils.parameters_to_vector(MLP().parameters()).detach().clone()


def load(vec, model=None):
    model = model or _MODEL
    nn.utils.vector_to_parameters(vec.clone(), model.parameters())
    return model


class Scaler:
    """Log transform of the heavy-tailed fields followed by standardisation with federated moments."""

    def __init__(self, mean, std):
        self.mean, self.std = np.asarray(mean, float), np.asarray(std, float)

    @staticmethod
    def logt(raw):
        z = np.asarray(raw, float).copy()
        z[:, 1:] = np.log1p(np.clip(z[:, 1:], 0, None))
        return z

    @classmethod
    def moments(cls, raw):
        z = cls.logt(raw)
        return len(z), z.sum(0), (z ** 2).sum(0)

    @classmethod
    def from_moments(cls, parts):
        n = sum(p[0] for p in parts)
        mean = sum(p[1] for p in parts) / n
        var = np.maximum(sum(p[2] for p in parts) / n - mean ** 2, 1e-12)
        return cls(mean, np.sqrt(var))

    def transform(self, raw):
        return ((self.logt(raw) - self.mean) / self.std).astype(np.float32)


def dilate(raw, factor):
    """Multiply the flow duration by `factor` and divide both rates by it; counts, bytes and protocol are untouched."""
    z = np.asarray(raw, float).copy()
    z[:, 5] *= factor
    z[:, 6] /= factor
    z[:, 7] /= factor
    return z


def views(raw, scaler):
    """Scaled copies of the records under every timing factor, stacked as [factor, record, feature]."""
    return torch.tensor(np.stack([scaler.transform(dilate(raw, f)) for f in FACTORS]))


def worst_view(model, xv, y, which):
    """For malicious records return the view, among `which`, with the lowest malicious score; benign records keep view 0."""
    x = xv[0].clone()
    mal = y > 0.5
    if mal.any():
        with torch.no_grad():
            scores = torch.stack([model(xv[v][mal]) for v in which], 1)
        pick = torch.tensor(which)[scores.argmin(1)]
        x[mal] = xv[pick, mal.nonzero().squeeze(1)]
    return x


def local_train(vec, xv, y, seed, steps_cap=None, epochs=1, batch=128, lr=0.01, model=None):
    """Timing-adversarial training from `vec`; returns the parameter change."""
    model = model or MLP()
    load(vec, model)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    n = len(y)
    done = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            ix = torch.as_tensor(order[s:s + batch])
            yb = y[ix]
            xb = xv[:, ix]
            pos = float(yb.sum())
            pw = torch.tensor(float(np.clip((len(yb) - pos) / max(pos, 1.0), 0.5, 3.0)))
            loss = F.binary_cross_entropy_with_logits(model(xb[0]), yb, pos_weight=pw)
            if pos > 0:
                xa = worst_view(model, xb, yb, TRAIN_VIEWS)
                loss = 0.45 * loss + 0.55 * F.binary_cross_entropy_with_logits(model(xa), yb, pos_weight=pw)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            done += 1
            if steps_cap and done >= steps_cap:
                break
        if steps_cap and done >= steps_cap:
            break
    return nn.utils.parameters_to_vector(model.parameters()).detach() - vec


def train_steps(vec, xv, y, seed, steps, lr):
    """Train for a fixed number of mini-batch steps and return the new parameters."""
    per_epoch = int(np.ceil(len(y) / 128))
    return vec + local_train(vec, xv, y, seed, steps_cap=steps, epochs=int(np.ceil(steps / per_epoch)), lr=lr)


def loss_gradient(vec, x, y):
    """Gradient of the unweighted cross-entropy at `vec`."""
    model = MLP()
    load(vec, model)
    model.zero_grad()
    F.binary_cross_entropy_with_logits(model(x), y).backward()
    return torch.cat([p.grad.reshape(-1) for p in model.parameters()]).detach()


def evaluate(vec, xv, y, family):
    """Clean and robust balanced accuracy, and the robust recall of every attack family.

    The robust figures take, for each malicious record, the timing factor that the detector scores lowest.
    """
    model = load(vec)
    model.eval()
    with torch.no_grad():
        clean = (model(xv[0]) >= 0).float()
        robust = (model(worst_view(model, xv, y, tuple(range(len(FACTORS))))) >= 0).float()
    def bacc(pred):
        tpr = float(pred[y > 0.5].mean()) if (y > 0.5).any() else float("nan")
        tnr = float(1 - pred[y < 0.5].mean()) if (y < 0.5).any() else float("nan")
        return 0.5 * (tpr + tnr)
    fam = np.asarray(family)
    rec = {f: float(robust[torch.as_tensor(fam == f)].mean()) for f in sorted(set(fam[y.numpy() > 0.5]))}
    return {"clean": bacc(clean), "robust": bacc(robust), "family_recall": rec}
