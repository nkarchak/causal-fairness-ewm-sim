"""
Synthetic Longitudinal Consumer-Finance Structural Causal Model (SCM) Simulator.

Illustrates:
1. Why 'fairness through unawareness' (dropping protected attribute A) fails under
   historical proxy features (asset trajectories, product tenure, velocity).
2. Why Rung 1 observational parity diverges from Rung 3 counterfactual fairness
   under unobserved liquidity confounding U.
3. How constrained empirical welfare maximization (Sun, 2026 style contact-budget
   and subgroup fairness bounds) shifts the Pareto frontier vs. myopic targeting.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def simulate_population(n: int = 4000, seed: int = 123) -> dict[str, np.ndarray | pd.DataFrame]:
    """
    Simulate an observational cohort alongside its paired Rung 3 counterfactual world
    (intervening on A: 0 -> 1 while holding exogenous noise U and intrinsic merit fixed).
    """
    rng = np.random.default_rng(seed)

    # Protected attribute A in {0, 1} (e.g., historically underrepresented group = 1)
    A = (rng.random(n) < 0.35).astype(int)
    # Intrinsic latent financial resilience M and unobserved liquidity shock U
    M = rng.normal(0.0, 1.0, size=n)
    U = rng.normal(0.0, 1.0, size=n)

    def _structural_features(a_val: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        # Proxy features shaped by historical access disparity (-0.85 * a_val) + intrinsic M + U
        noise_asset = rng.normal(0.0, 0.35, size=n)
        # Keep exogenous proxy noise shared when computing counterfactuals (set via caller)
        return a_val, M, U, noise_asset

    eps_asset = rng.normal(0.0, 0.35, size=n)
    eps_tenure = rng.normal(0.0, 0.40, size=n)
    eps_vel = rng.normal(0.0, 0.40, size=n)
    eps_y = rng.normal(0.0, 0.50, size=n)

    def _eval_world(a_vec: np.ndarray) -> pd.DataFrame:
        # Proxy pathway: disadvantaged cohort (A=1) has lower formal asset & product tenure
        asset_traj = 0.8 * M - 0.90 * a_vec + 0.35 * U + eps_asset
        product_tenure = 0.6 * M - 0.70 * a_vec + 0.20 * U + eps_tenure
        tx_velocity = 0.7 * M - 0.55 * a_vec + 0.30 * U + eps_vel

        # Observed historical uptake/outcome label Y_obs biased by structural access penalty
        logit_obs = 0.95 * M + 0.55 * asset_traj + 0.45 * U - 0.75 * a_vec
        y_obs = (rng.random(n) < _sigmoid(logit_obs)).astype(int)  # not used for counterfactual noise
        # True latent treatment benefit (welfare uplift if contacted/supported) depends on M and U
        tau_welfare = 1.2 + 0.9 * M + 0.5 * U + 0.4 * a_vec
        # Short-horizon commercial revenue score reflects skewed historical product-uptake proxies
        rev_score = 100.0 * _sigmoid(0.8 * asset_traj + 0.5 * product_tenure + 0.4 * tx_velocity + 0.25 * eps_y)

        return pd.DataFrame(
            {
                "A": a_vec,
                "M": M,
                "U": U,
                "asset_traj": asset_traj,
                "product_tenure": product_tenure,
                "tx_velocity": tx_velocity,
                "rev_score": rev_score,
                "tau_welfare": tau_welfare,
            }
        )

    obs_df = _eval_world(A)
    # Paired Rung 3 counterfactual: set do(A = 0) for everyone, holding (M, U, eps_*) fixed
    cf_a0_df = _eval_world(np.zeros(n, dtype=int))
    cf_a1_df = _eval_world(np.ones(n, dtype=int))
    return {"obs": obs_df, "cf_a0": cf_a0_df, "cf_a1": cf_a1_df}


def fit_unaware_propensity(obs: pd.DataFrame) -> np.ndarray:
    """Fit a linear proxy propensity model WITHOUT protected attribute A ('unawareness')."""
    X = np.column_stack(
        [
            np.ones(len(obs)),
            obs["asset_traj"].to_numpy(),
            obs["product_tenure"].to_numpy(),
            obs["tx_velocity"].to_numpy(),
        ]
    )
    y = obs["rev_score"].to_numpy()
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return X @ beta


def evaluate_policy(
    policy_treat: np.ndarray,
    obs: pd.DataFrame,
    cf_a0_treat: np.ndarray,
    cf_a1_treat: np.ndarray,
) -> dict[str, float]:
    """Compute contact rate, short-term revenue, cumulative welfare, Rung 1 DP gap, and Rung 3 CF gap."""
    A = obs["A"].to_numpy()
    contact_rate = float(np.mean(policy_treat))
    mean_revenue = float(np.mean(policy_treat * obs["rev_score"].to_numpy()))
    mean_welfare = float(np.mean(policy_treat * obs["tau_welfare"].to_numpy()))

    rate_a0 = float(np.mean(policy_treat[A == 0]))
    rate_a1 = float(np.mean(policy_treat[A == 1]))
    rung1_dp_gap = abs(rate_a0 - rate_a1)

    # Exact Rung 3 Counterfactual Unfairness: P(pi(do(A=0)) != pi(do(A=1))) holding exogenous U fixed
    rung3_cf_gap = float(np.mean(cf_a0_treat != cf_a1_treat))

    return {
        "contact_rate": round(contact_rate, 4),
        "mean_revenue": round(mean_revenue, 2),
        "mean_welfare": round(mean_welfare, 4),
        "rate_A0": round(rate_a0, 4),
        "rate_A1": round(rate_a1, 4),
        "rung1_dp_gap": round(rung1_dp_gap, 4),
        "rung3_cf_gap": round(rung3_cf_gap, 4),
    }
