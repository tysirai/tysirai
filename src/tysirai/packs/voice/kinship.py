"""Kinship heads on speaker embeddings: the trained systems of the KinshipVoice code.

A head reads `embedding` `(B, D)`, the output of a frozen speaker model, and gives the
representation of each clip in the two roles of a parent-child trial: `left` (as the parent)
and `right` (as the child). `score(left, right)` scores trials row by row, from the `left` of
their left clips and the `right` of their right clips; the evaluator calls it for a model
with the outputs `left` and `right` (`docs/reference/protocols.md`, Section 10).

`fit(triplets, seed=..., ...)` trains a head on training triplets (parent, child, negative
child, with the gender and language codes of the parent and the child), with the loops,
batches, random draws and defaults of the ported code, so a head trained on the same
embeddings and seed gives the same weights:

- `voice.ParentAffine@1`: a learned affine map of the parent embedding, scored by cosine
  against the child embedding (`train_euclidean_affine`).
- `voice.KinshipDisentangle@1`: the residual branch of the disentanglement bottleneck (a
  demographic branch, an adversarial branch behind gradient reversal, a decoder), scored by
  cosine (`train_disentangler`, config `disentangle_only`).
- `voice.KinshipHyperbolic@1`: a projector into the Poincare ball scored by the entailment
  cone energy (`train_hyperbolic`), after no first stage (`hyperbolic_only`), the
  disentanglement bottleneck (`full`) or an iterative null-space projection of gender
  (`train_nullspace.py`).
- `voice.KinshipTripletNet@1`: the TripletNet of Sun et al. (2024) on standardized
  embeddings, scored by the negative Euclidean distance (`sota_tripletnet.py`). The ported
  code standardizes the negative children of the test trials with the statistics of the
  training negatives; here every right clip uses the statistics of the training children,
  so a clip is scaled the same way whatever its label.

Ported from the KinshipVoice code (MIT, see NOTICE): `model.py`, `losses.py`,
`hyperbolic.py`, `nullspace.py`, `train.py`, `train_nullspace.py`, `sota_tripletnet.py`.

Built on: torch; scikit-learn for fitting the null-space projection only.
"""

from __future__ import annotations

import random
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor, register_tag
from tysirai.packs.voice.speakers import EMBEDDING

REPRESENTATION = register_tag("kinship.representation")
_IN = Tensor("B", "D", semantic=EMBEDDING)
_OUT = Tensor("B", "H", semantic=REPRESENTATION)
EPS = 1e-6

__all__ = [
    "KinshipDisentangle",
    "KinshipHyperbolic",
    "KinshipTripletNet",
    "ParentAffine",
    "Triplets",
    "entailment_energy",
    "poincare_distance",
]


@dataclass
class Triplets:
    """Training triplets: embeddings `(N, D)` and integer codes `(N,)`, one row per
    (positive, negative) pair, in the order of the training file."""

    parent: torch.Tensor
    child: torch.Tensor
    negative: torch.Tensor
    parent_gender: torch.Tensor
    child_gender: torch.Tensor
    parent_language: torch.Tensor
    child_language: torch.Tensor


# Poincare ball (hyperbolic.py)


def _clamp_norm(x: torch.Tensor, max_norm: float = 1.0 - 1e-3) -> torch.Tensor:
    norm = x.norm(dim=-1, keepdim=True).clamp_min(EPS)
    factor = torch.where(norm > max_norm, max_norm / norm, torch.ones_like(norm))
    return x * factor


def _expmap0(v: torch.Tensor, c: float = 1.0) -> torch.Tensor:
    sqrt_c = c**0.5
    v_norm = v.norm(dim=-1, keepdim=True).clamp_min(EPS)
    coef = torch.tanh(sqrt_c * v_norm) / (sqrt_c * v_norm)
    return _clamp_norm(coef * v)


def _mobius_add(x: torch.Tensor, y: torch.Tensor, c: float = 1.0) -> torch.Tensor:
    x2 = (x * x).sum(dim=-1, keepdim=True)
    y2 = (y * y).sum(dim=-1, keepdim=True)
    xy = (x * y).sum(dim=-1, keepdim=True)
    num = (1 + 2 * c * xy + c * y2) * x + (1 - c * x2) * y
    denom = (1 + 2 * c * xy + c * c * x2 * y2).clamp_min(EPS)
    return _clamp_norm(num / denom)


def poincare_distance(x: torch.Tensor, y: torch.Tensor, c: float = 1.0) -> torch.Tensor:
    """Geodesic distance in the Poincare ball of curvature `-c`."""
    sqrt_c = c**0.5
    diff_norm = _mobius_add(-x, y, c=c).norm(dim=-1).clamp(max=1 - EPS)
    return (2 / sqrt_c) * torch.atanh((sqrt_c * diff_norm).clamp(max=1 - EPS))


def _half_aperture(x: torch.Tensor, K: float = 0.1, c: float = 1.0) -> torch.Tensor:
    r = (c**0.5 * x.norm(dim=-1)).clamp(min=EPS, max=1 - EPS)
    return torch.asin((K * (1 - r * r) / r).clamp(min=-1 + EPS, max=1 - EPS))


def _cone_angle(x: torch.Tensor, y: torch.Tensor, c: float = 1.0) -> torch.Tensor:
    x2 = (x * x).sum(dim=-1)
    y2 = (y * y).sum(dim=-1)
    xy = (x * y).sum(dim=-1)
    x_norm = x.norm(dim=-1).clamp_min(EPS)
    e_dist = (x - y).norm(dim=-1).clamp_min(EPS)
    numer = xy * (1 + c * x2) - c * x2 * (1 + c * y2)
    denom = x_norm * e_dist * torch.sqrt((1 + c * c * x2 * y2 - 2 * c * xy).clamp_min(EPS))
    return torch.acos((numer / denom.clamp_min(EPS)).clamp(min=-1 + EPS, max=1 - EPS))


def entailment_energy(
    parent: torch.Tensor, child: torch.Tensor, K: float = 0.1, c: float = 1.0
) -> torch.Tensor:
    """Entailment cone energy (Ganea et al., 2018): zero when `child` is inside the cone of
    `parent`; not symmetric."""
    return torch.clamp(_cone_angle(parent, child, c=c) - _half_aperture(parent, K=K, c=c), min=0.0)


# Training helpers (train.py, losses.py)


def _batches(n: int, batch_size: int, rng: random.Random) -> Iterator[list[int]]:
    idx = list(range(n))
    rng.shuffle(idx)
    for i in range(0, n, batch_size):
        yield idx[i : i + batch_size]


class _GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, lambd: float) -> torch.Tensor:
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        return -ctx.lambd * grad_output, None


class Bottleneck(nn.Module):
    """The disentanglement bottleneck of `model.py` (`DisentangleBottleneck`), unchanged."""

    def __init__(self, dim: int, genders: int, languages: int) -> None:
        super().__init__()
        self.demo_head = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim))
        self.res_head = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim))
        self.gender_clf = nn.Linear(dim, genders)
        self.lang_clf = nn.Linear(dim, languages)
        self.adv_gender_clf = nn.Linear(dim, genders)
        self.adv_lang_clf = nn.Linear(dim, languages)
        self.decoder = nn.Sequential(nn.Linear(dim + dim, dim), nn.ReLU(), nn.Linear(dim, dim))
        self.grl_lambda = 0.0

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        e_demo = self.demo_head(x)
        e_res = self.res_head(x)
        rev = _GradientReversal.apply
        return {
            "e_res": e_res,
            "x_recon": self.decoder(torch.cat([e_demo, e_res], dim=-1)),
            "gender_logits": self.gender_clf(e_demo),
            "lang_logits": self.lang_clf(e_demo),
            "adv_gender_logits": self.adv_gender_clf(rev(e_res, self.grl_lambda)),
            "adv_lang_logits": self.adv_lang_clf(rev(e_res, self.grl_lambda)),
        }


def _train_bottleneck(
    model: Bottleneck,
    t: Triplets,
    *,
    seed: int,
    epochs: int,
    lr: float,
    grl_lambda: float,
    recon_weight: float,
    anti_collapse: str,
    weight_decay: float,
) -> None:
    """`train_disentangler`: demographic labels only, pooled over parent and child."""
    ce = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    rng = random.Random(seed)
    x = torch.cat([t.parent, t.child], dim=0)
    gender = torch.cat([t.parent_gender, t.child_gender], dim=0)
    lang = torch.cat([t.parent_language, t.child_language], dim=0)
    target_norm_sq = x.pow(2).sum(dim=-1).mean().item()
    for epoch in range(epochs):
        progress = epoch / max(1, epochs - 1)
        model.grl_lambda = grl_lambda * (2.0 / (1.0 + np.exp(-10.0 * progress)) - 1.0)
        for idx in _batches(x.shape[0], 128, rng):
            i = torch.tensor(idx)
            out = model(x[i])
            demo = ce(out["gender_logits"], gender[i]) + ce(out["lang_logits"], lang[i])
            adv = ce(out["adv_gender_logits"], gender[i]) + ce(out["adv_lang_logits"], lang[i])
            scale = torch.tensor(0.0)
            if anti_collapse == "reconstruction":
                aux = F.mse_loss(out["x_recon"], x[i])
            elif anti_collapse == "variance":
                e_res = out["e_res"]
                aux = F.relu(5.0 - torch.sqrt(e_res.var(dim=0) + 1e-4)).mean()
                scale = (e_res.pow(2).sum(dim=-1) - target_norm_sq).pow(2).mean()
            else:
                raise ValueError(f"anti_collapse: {anti_collapse!r}")
            loss = demo + adv + recon_weight * aux + 1e-3 * scale
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            opt.step()


def _fit_nullspace(x: np.ndarray, labels: np.ndarray, iterations: int, min_acc: float = 0.55):
    """`fit_nullspace_projector` (Ravfogel et al., 2020): the projection `(D, D)` and the
    accuracy of the classifier at each step."""
    try:
        from sklearn.linear_model import LogisticRegression
        from threadpoolctl import threadpool_limits
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("fitting the null-space projection needs scikit-learn") from exc
    with threadpool_limits(limits=1, user_api="blas"):  # more BLAS threads change the last bits
        return _nullspace_steps(LogisticRegression, x, labels, iterations, min_acc)


def _nullspace_steps(LogisticRegression, x, labels, iterations, min_acc):
    dim = x.shape[1]
    P = np.eye(dim)
    x_proj = x.copy()
    log = []
    for _ in range(iterations):
        if len(np.unique(labels)) < 2:
            break
        clf = LogisticRegression(max_iter=2000)
        clf.fit(x_proj, labels)
        acc = clf.score(x_proj, labels)
        log.append(float(acc))
        if acc < min_acc:
            break
        w = clf.coef_[0]
        w = w / (np.linalg.norm(w) + 1e-8)
        P_i = np.eye(dim) - np.outer(w, w)
        P = P_i @ P
        x_proj = x_proj @ P_i.T
    return P, log


def _seed(seed: int) -> None:
    """`set_seed` of the ported code; called where it starts a run."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# Heads


class _Head(Node):
    """A head: `embedding` in, `left` and `right` out, `score` for trials."""

    inputs: ClassVar[dict[str, Port]] = {"embedding": _IN}
    outputs: ClassVar[dict[str, Port]] = {"left": _OUT, "right": _OUT}

    def score(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        """Scores `(N,)` of trials, from `(N, H)` left and right representations."""
        return F.cosine_similarity(left, right, dim=-1)


@register_node("voice.ParentAffine@1")
class ParentAffine(_Head):
    """Affine map of the parent embedding; the child embedding is kept (`dim`: D)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.affine = nn.Linear(dim, dim)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        e = inputs["embedding"]
        return {"left": self.affine(e), "right": e}

    def fit(self, t: Triplets, *, seed: int = 0, epochs: int = 15, lr: float = 1e-3) -> None:
        """`train_euclidean_affine`: cosine margin 0.3, Adam, batches of 128."""
        _seed(seed)
        self.affine = nn.Linear(self.dim, self.dim)
        opt = torch.optim.Adam(self.affine.parameters(), lr=lr)
        rng = random.Random(seed)
        for _ in range(epochs):
            for idx in _batches(t.parent.shape[0], 128, rng):
                i = torch.tensor(idx)
                parent = self.affine(t.parent[i])
                pos = F.cosine_similarity(parent, t.child[i], dim=-1)
                neg = F.cosine_similarity(parent, t.negative[i], dim=-1)
                loss = F.relu(0.3 - pos + neg).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()


@register_node("voice.KinshipDisentangle@1")
class KinshipDisentangle(_Head):
    """The residual branch of the bottleneck, for both roles (`dim`: D; `genders` and
    `languages`: the number of codes of the training file)."""

    def __init__(self, dim: int, genders: int, languages: int) -> None:
        super().__init__()
        self.dim, self.genders, self.languages = dim, genders, languages
        self.bottleneck = Bottleneck(dim, genders, languages)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        e_res = self.bottleneck.res_head(inputs["embedding"])
        return {"left": e_res, "right": e_res}

    def fit(
        self,
        t: Triplets,
        *,
        seed: int = 0,
        disentangle_epochs: int = 40,
        lr: float = 1e-3,
        grl_lambda: float = 1.0,
        recon_weight: float = 1.0,
        anti_collapse: str = "reconstruction",
        weight_decay: float = 0.0,
    ) -> None:
        """`train.py --config disentangle_only`."""
        _seed(seed)
        self.bottleneck = Bottleneck(self.dim, self.genders, self.languages)
        _train_bottleneck(
            self.bottleneck, t, seed=seed, epochs=disentangle_epochs, lr=lr,
            grl_lambda=grl_lambda, recon_weight=recon_weight, anti_collapse=anti_collapse,
            weight_decay=weight_decay,
        )  # fmt: skip


@register_node("voice.KinshipHyperbolic@1")
class KinshipHyperbolic(_Head):
    """A first stage (`stage1`: `none`, `disentangle` or `nullspace`), then a linear map into
    the Poincare ball (curvature -1); trials are scored by the negative entailment energy
    (K 0.1). `dim`: D; `genders` and `languages` for `disentangle`."""

    def __init__(
        self, dim: int, stage1: str = "none", genders: int = 0, languages: int = 0
    ) -> None:
        super().__init__()
        if stage1 not in ("none", "disentangle", "nullspace"):
            raise ValueError(f"stage1: {stage1!r} is not none, disentangle or nullspace")
        if stage1 == "disentangle" and (genders < 1 or languages < 1):
            raise ValueError("stage1 disentangle needs genders and languages")
        self.dim, self.stage1, self.genders, self.languages = dim, stage1, genders, languages
        self.bottleneck = Bottleneck(dim, genders, languages) if stage1 == "disentangle" else None
        self.register_buffer("projection", torch.eye(dim), persistent=stage1 == "nullspace")
        self.proj = nn.Linear(dim, dim)

    def residual(self, e: torch.Tensor) -> torch.Tensor:
        """The input of the projector: the embedding after the first stage."""
        if self.bottleneck is not None:
            return self.bottleneck.res_head(e)
        if self.stage1 == "nullspace":
            return e @ self.projection.T
        return e

    def forward(self, **inputs: Any) -> dict[str, Any]:
        h = _expmap0(self.proj(self.residual(inputs["embedding"])))
        return {"left": h, "right": h}

    def score(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        return -entailment_energy(left, right)

    def fit(
        self,
        t: Triplets,
        *,
        seed: int = 0,
        epochs: int = 15,
        disentangle_epochs: int = 40,
        lr: float = 1e-3,
        grl_lambda: float = 1.0,
        recon_weight: float = 1.0,
        anti_collapse: str = "reconstruction",
        weight_decay: float = 0.0,
        iterations: int = 15,
    ) -> dict[str, Any]:
        """`train.py --config full` or `hyperbolic_only`, or `train_nullspace.py`; returns
        the accuracy of each null-space step (`nullspace_log`)."""
        _seed(seed)
        info: dict[str, Any] = {}
        if self.stage1 == "disentangle":
            self.bottleneck = Bottleneck(self.dim, self.genders, self.languages)
            _train_bottleneck(
                self.bottleneck, t, seed=seed, epochs=disentangle_epochs, lr=lr,
                grl_lambda=grl_lambda, recon_weight=recon_weight, anti_collapse=anti_collapse,
                weight_decay=weight_decay,
            )  # fmt: skip
            self.bottleneck.eval()
        elif self.stage1 == "nullspace":
            x = torch.cat([t.parent, t.child], dim=0).numpy()
            labels = torch.cat([t.parent_gender, t.child_gender], dim=0).numpy()
            P, info["nullspace_log"] = _fit_nullspace(x, labels, iterations)
            self.projection = torch.from_numpy(P).float()
        self.proj = nn.Linear(self.dim, self.dim)
        opt = torch.optim.Adam(self.proj.parameters(), lr=lr)
        rng = random.Random(seed)
        for _ in range(epochs):
            for idx in _batches(t.parent.shape[0], 128, rng):
                i = torch.tensor(idx)
                with torch.no_grad():
                    p, c, n = (self.residual(x[i]) for x in (t.parent, t.child, t.negative))
                p, c, n = (_expmap0(self.proj(x)) for x in (p, c, n))
                loss = entailment_energy(p, c).mean() + F.relu(0.3 - entailment_energy(p, n)).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        return info


class _TripletNet(nn.Module):
    """`TripletNetSOTA` of `sota_tripletnet.py`, unchanged."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, 256, bias=False)
        self.bn1 = nn.BatchNorm1d(256)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(256, 128, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.relu(self.bn1(self.fc1(x))))


@register_node("voice.KinshipTripletNet@1")
class KinshipTripletNet(_Head):
    """The TripletNet of Sun et al. (2024) on embeddings standardized with the statistics of
    the training parents (left) and children (right); trials are scored by the negative
    Euclidean distance. `dim`: D."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.net = _TripletNet(dim)
        for name in ("left_mean", "left_std", "right_mean", "right_std"):
            self.register_buffer(
                name, torch.zeros(1, dim) if "mean" in name else torch.ones(1, dim)
            )

    def forward(self, **inputs: Any) -> dict[str, Any]:
        e = inputs["embedding"]
        left = self.net((e - self.left_mean) / self.left_std)
        right = self.net((e - self.right_mean) / self.right_std)
        return {"left": left, "right": right}

    def score(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        return -F.pairwise_distance(left, right)

    def fit(self, t: Triplets, *, seed: int = 0, epochs: int = 5, lr: float = 1e-3) -> None:
        """`sota_tripletnet.py`: SGD (momentum 0.9), batches of 32, margin 1, L2 term 1e-3."""
        _seed(seed)

        def stats(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return x.mean(dim=0, keepdim=True), x.std(dim=0, keepdim=True) + 1e-8

        self.left_mean, self.left_std = stats(t.parent)
        self.right_mean, self.right_std = stats(t.child)
        neg_mean, neg_std = stats(t.negative)  # the training negatives use their own, as ported
        anchor = (t.parent - self.left_mean) / self.left_std
        positive = (t.child - self.right_mean) / self.right_std
        negative = (t.negative - neg_mean) / neg_std
        self.net = _TripletNet(self.dim)
        opt = torch.optim.SGD(self.net.parameters(), lr=lr, momentum=0.9)
        self.net.train()
        for _ in range(epochs):
            n = anchor.shape[0]
            idx = torch.randperm(n)
            for s in range(0, n, 32):
                b = idx[s : s + 32]
                if len(b) < 2:  # BatchNorm cannot train on one row (the paper code fails here)
                    continue
                opt.zero_grad()
                a, p, q = self.net(anchor[b]), self.net(positive[b]), self.net(negative[b])
                pos_dist = F.pairwise_distance(a, p)
                neg_dist = F.pairwise_distance(a, q)
                loss = torch.relu(pos_dist - neg_dist + 1).mean()
                loss = loss + 1e-3 * (a.norm(2) + p.norm(2) + q.norm(2)).mean()
                loss.backward()
                opt.step()
        self.net.eval()
