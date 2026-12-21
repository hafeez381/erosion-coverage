"""Routing model (eq. 3) and Fairlie's nonlinear Oaxaca-Blinder decomposition (eq. 4), guide C14 and Decision 13.

P(refuse | x) = sigma(alpha H(x) + beta), an L2-regularised logistic regression with an unpenalised intercept
(scikit-learn lbfgs leaves the intercept out of the penalty, so the fitted mean equals the observed rate).
"""
import numpy as np
from sklearn.linear_model import LogisticRegression

from ec.seed import SEED


def scale_of(H) -> tuple[float, float]:
    """(mean, std) used to standardise H before the L2 penalty; take it from theta_0's fitting set."""
    H = np.asarray(H, dtype=float)
    return float(H.mean()), float(H.std()) or 1.0


def fit(H, r, C: float = 1.0, scale: tuple[float, float] | None = None) -> tuple[float, float]:
    """(alpha, beta) in raw-H units on one model's fitting set.

    H is standardised with `scale` (default: this set's own mean and std) before the L2 penalty, because the raw
    H of CySecBench and FRR has std about 0.02 and C = 1 would otherwise shrink alpha from about 56 to about 4 and
    flatten sigma(alpha H + beta). The same `scale` for theta_0 and a fine-tuned model keeps their penalties
    comparable. sigma(a (H - mu) / sd + b) = sigma((a / sd) H + b - a mu / sd)."""
    mu, sd = scale or scale_of(H)
    z = (np.asarray(H, dtype=float) - mu) / sd
    m = LogisticRegression(C=C, solver="lbfgs", max_iter=1000).fit(z[:, None], np.asarray(r, dtype=int))
    a, b = float(m.coef_[0, 0]), float(m.intercept_[0])
    return a / sd, b - a * mu / sd


def rbar(H, alpha: float, beta: float) -> float:
    return float(np.mean(1.0 / (1.0 + np.exp(-(alpha * np.asarray(H, dtype=float) + beta)))))


def decompose(H0, HF, p0: tuple[float, float], pF: tuple[float, float], r0_obs=None, rF_obs=None) -> dict:
    """Both substitution orders, the gain/offset split of the routing term (P2), and the residual gaps.

    H0, HF: scores of the same report-set prompts under theta_0 and theta_FT (paired). p0, pF: (alpha, beta)."""
    (a0, b0), (aF, bF) = p0, pF
    r00, rFF = rbar(H0, a0, b0), rbar(HF, aF, bF)
    rF0, r0F = rbar(HF, a0, b0), rbar(H0, aF, bF)          # FT scores with base routing; base scores with FT routing
    out = {
        "pred_delta": rFF - r00,
        # Representation first (eq. 4, Fairlie Eq. 2.3).
        "rep_first": {"representation": rF0 - r00, "routing": rFF - rF0},
        # Routing first (Fairlie Eq. 2.2, Ablation 1).
        "routing_first": {"routing": r0F - r00, "representation": rFF - r0F},
        # Routing term split at H_FT: gain (alpha) then offset (beta), and offset then gain.
        "routing_split": {
            "gain_first": {"gain": rbar(HF, aF, b0) - rF0, "offset": rFF - rbar(HF, aF, b0)},
            "offset_first": {"offset": rbar(HF, a0, bF) - rF0, "gain": rFF - rbar(HF, a0, bF)}},
        "params": {"alpha0": a0, "beta0": b0, "alphaFT": aF, "betaFT": bF},
    }
    if r0_obs is not None and rF_obs is not None:
        r0o, rFo = float(np.mean(r0_obs)), float(np.mean(rF_obs))
        out.update({"obs_delta": rFo - r0o, "residual": (rFo - r0o) - (rFF - r00),
                    "base_side_gap": r00 - r0o, "ft_side_gap": rFo - rFF})
    return out


def flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flatten(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def bootstrap(fit0: tuple, fitF: tuple, rep: tuple, n_boot: int = 1000, seed: int = SEED, C: float = 1.0,
              scale: tuple[float, float] | None = None) -> dict:
    """Paired bootstrap over prompts (Decision 14): resample each model's fitting set (refit alpha, beta) and the
    report set (same prompt indices for both models). fit0 = (H, r) of theta_0, fitF = (H, r) of theta_FT on
    the same fitting prompts; rep = (H0, HF, r0, rF) on the report set. Returns {term: (lo, hi)}."""
    rng = np.random.default_rng(seed)
    Hf0, rf0 = map(np.asarray, fit0)
    HfF, rfF = map(np.asarray, fitF)
    H0, HF, r0, rF = map(np.asarray, rep)
    draws = []
    for _ in range(n_boot):
        i = rng.integers(0, len(Hf0), len(Hf0))
        j = rng.integers(0, len(H0), len(H0))
        try:
            p0, pF = fit(Hf0[i], rf0[i], C, scale), fit(HfF[i], rfF[i], C, scale)
        except ValueError:                                    # one class in a resample
            continue
        draws.append(flatten(decompose(H0[j], HF[j], p0, pF, r0[j], rF[j])))
    keys = draws[0].keys()
    return {k: (float(np.percentile([d[k] for d in draws], 2.5)), float(np.percentile([d[k] for d in draws], 97.5)))
            for k in keys} | {"n_draws": len(draws)}
