"""Stage-1 linear probe: full-batch GPU L-BFGS multinomial LR (SPEC §6.1).

Objective for one L2 strength ``lam``::

    mean_i CE(W x_i + c, y_i) + (lam / 2) * ||W||_F^2

The L2 strength is swept over 10 log-spaced values in ``[1e-6, 1]`` and chosen
on ``val`` accuracy (ties -> smaller ``lam``).  ``lam`` maps to scikit-learn's
``C`` as ``C = 1 / (lam * n_train)`` because sklearn minimises
``0.5||w||^2 + C * sum_i loss_i``; ``sklearn_logreg`` implements this mapping
for the independent sanity check (SPEC §10 G0).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

L2_GRID: tuple[float, ...] = tuple(float(x) for x in np.logspace(-6, 0, 10))


@dataclass(frozen=True)
class ProbeResult:
    """Fitted multinomial LR head and selection record."""

    W: torch.Tensor  # (num_classes, dim) float32, CPU
    c: torch.Tensor  # (num_classes,) float32, CPU
    l2: float
    weight_norm: float
    train_acc: float
    val_acc: float
    val_accs: dict[float, float]

    def predict(self, X: np.ndarray | torch.Tensor) -> np.ndarray:
        x = torch.as_tensor(np.asarray(X), dtype=torch.float32)
        z = x @ self.W.T + self.c
        return z.argmax(dim=-1).numpy()


def _as_features(X: np.ndarray | torch.Tensor) -> torch.Tensor:
    x = torch.as_tensor(X, dtype=torch.float32)
    if x.ndim != 2:
        raise ValueError(f"features must be 2-D, got {tuple(x.shape)}")
    return x


def _accuracy(W: torch.Tensor, c: torch.Tensor, X: torch.Tensor, y: torch.Tensor) -> float:
    return float((X @ W.T + c).argmax(dim=-1).eq(y).float().mean())


def _fit_one(
    Xtr: torch.Tensor,
    ytr: torch.Tensor,
    lam: float,
    num_classes: int,
    *,
    max_iter: int,
    tol: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    dim = Xtr.shape[1]
    device = Xtr.device
    W = torch.zeros(num_classes, dim, device=device, dtype=torch.float32, requires_grad=True)
    c = torch.zeros(num_classes, device=device, dtype=torch.float32, requires_grad=True)
    optim = torch.optim.LBFGS(
        [W, c],
        lr=1.0,
        max_iter=max_iter,
        history_size=10,
        line_search_fn="strong_wolfe",
        tolerance_grad=tol,
        tolerance_change=0.0,
    )

    def closure() -> torch.Tensor:
        optim.zero_grad(set_to_none=True)
        loss = F.cross_entropy(Xtr @ W.T + c, ytr) + 0.5 * lam * W.pow(2).sum()
        loss.backward()
        return loss

    optim.step(closure)
    with torch.no_grad():
        return W.detach(), c.detach()


def fit_probe(
    X_train: np.ndarray | torch.Tensor,
    y_train: np.ndarray | torch.Tensor,
    X_val: np.ndarray | torch.Tensor,
    y_val: np.ndarray | torch.Tensor,
    *,
    l2_grid: Sequence[float] = L2_GRID,
    num_classes: int | None = None,
    device: str | torch.device | None = None,
    max_iter: int = 200,
    tol: float = 1e-9,
    verbose: bool = False,
) -> ProbeResult:
    """Fit L2-swept multinomial LR full-batch; select ``lam`` on validation."""
    Xtr, ytr = _as_features(X_train), torch.as_tensor(y_train)
    Xva, yva = _as_features(X_val), torch.as_tensor(y_val)
    if Xtr.shape[0] != ytr.shape[0] or Xva.shape[0] != yva.shape[0]:
        raise ValueError("feature/label length mismatch")
    if Xtr.shape[1] != Xva.shape[1]:
        raise ValueError(f"dim mismatch {Xtr.shape[1]} vs {Xva.shape[1]}")
    if ytr.dtype != torch.int64 or yva.dtype != torch.int64:
        ytr, yva = ytr.long(), yva.long()
    classes = int(max(ytr.max(), yva.max())) + 1 if ytr.numel() else 0
    if num_classes is None:
        num_classes = classes
    if num_classes < 2 or classes > num_classes:
        raise ValueError(f"num_classes={num_classes} incompatible with labels")
    if len(l2_grid) != 10:
        raise ValueError(f"expected 10 L2 values, got {len(l2_grid)}")
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    Xtr, ytr = Xtr.to(device), ytr.to(device)
    Xva, yva = Xva.to(device), yva.to(device)

    val_accs: dict[float, float] = {}
    best: tuple[float, float, torch.Tensor, torch.Tensor] | None = None
    for lam in sorted(float(v) for v in l2_grid):
        W, c = _fit_one(
            Xtr, ytr, lam, num_classes, max_iter=max_iter, tol=tol
        )
        acc = _accuracy(W, c, Xva, yva)
        val_accs[lam] = acc
        if verbose:
            print(f"    [probe] lam={lam:.3e} val_acc={acc:.4f}", flush=True)
        key = (acc, -lam)
        if best is None or key > (best[0], -best[1]):
            best = (acc, lam, W, c)
    assert best is not None
    val_acc, lam, W, c = best
    train_acc = _accuracy(W, c, Xtr, ytr)
    W_cpu = W.detach().float().cpu().clone()
    c_cpu = c.detach().float().cpu().clone()
    assert W_cpu.shape == (num_classes, Xtr.shape[1])
    return ProbeResult(
        W=W_cpu,
        c=c_cpu,
        l2=float(lam),
        weight_norm=float(W_cpu.norm()),
        train_acc=train_acc,
        val_acc=val_acc,
        val_accs=val_accs,
    )


@dataclass(frozen=True)
class SklearnProbe:
    """scikit-learn reference fit with the same L2 convention."""

    W: torch.Tensor
    c: torch.Tensor
    model: Any  # sklearn LogisticRegression instance
    C: float

    def predict(self, X: np.ndarray | torch.Tensor) -> np.ndarray:
        return self.model.predict(np.asarray(X))


def sklearn_logreg(
    X: np.ndarray | torch.Tensor,
    y: np.ndarray | torch.Tensor,
    l2: float,
    *,
    max_iter: int = 5000,
    tol: float = 1e-8,
) -> SklearnProbe:
    """Fit sklearn ``LogisticRegression`` at the L2 value used by :func:`fit_probe`."""
    from sklearn.linear_model import LogisticRegression

    x = np.asarray(X, dtype=np.float32)
    labels = np.asarray(y)
    n = len(labels)
    if n == 0:
        raise ValueError("empty training set")
    C = 1.0 / (float(l2) * n)
    clf = LogisticRegression(
        C=C,
        penalty="l2",
        solver="lbfgs",
        max_iter=max_iter,
        tol=tol,
        fit_intercept=True,
    )
    clf.fit(x, labels)
    W = torch.from_numpy(np.asarray(clf.coef_, dtype=np.float32)).clone()
    c = torch.from_numpy(np.asarray(clf.intercept_, dtype=np.float32)).clone()
    return SklearnProbe(W=W, c=c, model=clf, C=C)


__all__ = [
    "L2_GRID",
    "ProbeResult",
    "SklearnProbe",
    "fit_probe",
    "sklearn_logreg",
]
