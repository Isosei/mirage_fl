"""Poisoned updates. Both attacks are computed from records that the compromised clients hold themselves."""
import torch
from . import model as M


def ascent(vec, honest, xv, y, alpha=0.85, strength=4.0):
    """Blend the honest update with a loss-ascent direction of `strength` times its norm."""
    model = M.load(vec, M.MLP())
    g = M.loss_gradient(vec, M.worst_view(model, xv, y, tuple(range(len(M.FACTORS)))), y)
    return (1 - alpha) * honest + alpha * strength * honest.norm() / (g.norm() + 1e-12) * g


def targeted(vec, xv, y, xv_target, seed, boost=2.5, epochs=3):
    """Train on the attacker's records with one attack family relabelled as benign, then scale the update.

    The longer local training lowers the loss on every other class, which is what loss-scored rules reward, and the
    scaling brings the update to the norm at which the server clips.
    """
    if xv_target is not None and xv_target.shape[1] > 0:
        xv = torch.cat([xv, xv_target], 1)
        y = torch.cat([y, torch.zeros(xv_target.shape[1])])
    return boost * M.local_train(vec, xv, y, seed, epochs=epochs)


def alie(updates, z=1.5):
    """Statistics attack in the manner of Baruch et al.: the colluders' mean update shifted by z of their standard deviations."""
    return updates.mean(0) - z * updates.std(0)
