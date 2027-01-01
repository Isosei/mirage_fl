"""Unit tests of the aggregation rules, the scaler and the timing views."""
import numpy as np
import torch
from panelfl import model as M, rules as R


def toy_updates(k=20, bad=4, dim=50, seed=0):
    g = torch.Generator().manual_seed(seed)
    D = 0.1 * torch.randn(k, dim, generator=g) + 1.0
    D[:bad] = -5.0
    return D


def test_minimax_weights_respect_cap_and_floor():
    rng = np.random.default_rng(0)
    L = rng.random((20, 4))
    w = R.minimax_weights(L, cap=0.09, shrink=0.85)
    assert abs(w.sum() - 1) < 1e-9
    assert w.min() >= 0.15 / 20 - 1e-9
    assert w.max() <= 0.15 / 20 + 0.85 * 0.09 + 1e-9


def test_minimax_prefers_low_worst_case_loss():
    L = np.ones((20, 3))
    L[7] = 0.1
    w = R.minimax_weights(L, cap=0.09, shrink=0.85)
    assert w.argmax() == 7


def test_clip_bounds_every_norm():
    D = toy_updates()
    D[0] *= 100
    C = R.clip(D)
    assert float(C.norm(dim=1).max()) <= 2.5 * float(D.norm(dim=1).median()) + 1e-4


def test_geometric_rules_ignore_outliers():
    D = toy_updates()
    ctx = R.Context(assumed_bad=5)
    for rule in (R.krum, R.trimmed_mean, R.geometric_median):
        agg, _ = rule(torch.zeros(50), D, ctx)
        assert float(agg.mean()) > 0.5, rule.__name__
    agg, _ = R.fedavg(torch.zeros(50), D, ctx)
    assert float(agg.mean()) < 0.5


def test_scaler_from_moments_matches_pooled_statistics():
    rng = np.random.default_rng(1)
    parts = [np.abs(rng.normal(size=(n, 8))) * 50 for n in (30, 70, 110)]
    s = M.Scaler.from_moments([M.Scaler.moments(p) for p in parts])
    z = M.Scaler.logt(np.concatenate(parts))
    assert np.allclose(s.mean, z.mean(0))
    assert np.allclose(s.std, z.std(0))


def test_dilation_changes_only_timing_fields():
    raw = np.arange(16, dtype=float).reshape(2, 8) + 1
    out = M.dilate(raw, 2.0)
    assert np.allclose(out[:, :5], raw[:, :5])
    assert np.allclose(out[:, 5], raw[:, 5] * 2)
    assert np.allclose(out[:, 6:], raw[:, 6:] / 2)


def test_panel_rules_run_and_return_a_distribution():
    rng = np.random.default_rng(2)
    raw = np.abs(rng.normal(size=(200, 8))) * 10
    y = torch.tensor((rng.random(200) > 0.4).astype(np.float32))
    fam = np.where(y.numpy() > 0.5, "dos", "benign")
    s = M.Scaler.from_moments([M.Scaler.moments(raw)])
    panel = R.Panel(M.views(raw, s), y, fam)
    base = M.init_vector(0)
    D = torch.stack([M.local_train(base, panel.xv, panel.y, seed=i) for i in range(8)])
    ctx = R.Context(panel=panel, assumed_bad=2)
    for name in R.PANEL_RULES:
        agg, w = R.RULES[name](base, D, ctx)
        assert agg.shape == base.shape and np.isfinite(w).all(), name
        if name != "FLTrust":
            assert abs(w.sum() - 1) < 1e-6, name


def test_statistics_attack_shifts_the_colluders_mean():
    from panelfl import attacks
    U = torch.tensor([[1.0, 2.0], [3.0, 2.0], [5.0, 2.0]])
    out = attacks.alie(U, z=1.0)
    assert torch.allclose(out, torch.tensor([3.0 - 2.0, 2.0]))


def test_split_is_deterministic_and_disjoint():
    import pandas as pd
    from panelfl import data
    rng = np.random.default_rng(3)
    n = 3000
    df = pd.DataFrame({c: np.abs(rng.normal(size=n)) for c in data.FEATURES})
    df["label"] = (rng.random(n) > 0.5).astype(int)
    df["family"] = np.where(df.label == 1, rng.choice(["dos", "scan"], n), "benign")
    a = data.split(df, df, seed=7, k=5, train_cap=2000, test_cap=500)
    b = data.split(df, df, seed=7, k=5, train_cap=2000, test_cap=500)
    assert a[0].equals(b[0]) and a[2] == b[2]
    flat = [i for part in a[2] for i in part]
    assert len(flat) == len(set(flat)) == len(a[1]) and len(a[0]) == data.PANEL_SLOTS


def test_minimax_ablations_remove_the_weight_floor():
    L = np.ones((20, 3))
    L[:3] = 0.1
    assert R.minimax_weights(L, cap=0.09, shrink=0.85).min() > 0
    assert R.minimax_weights(L, cap=1.0, shrink=1.0).min() == 0
