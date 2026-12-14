"""Unit tests for the synthetic SCM credit & constrained welfare fairness audit."""

import unittest
import numpy as np

from src.scm_credit import evaluate_policy, fit_unaware_propensity, simulate_population


class TestSCMCreditAudit(unittest.TestCase):
    def test_unawareness_retains_large_counterfactual_disparity(self):
        sim = simulate_population(n=2000, seed=7)
        obs = sim["obs"]
        cf0 = sim["cf_a0"]
        cf1 = sim["cf_a1"]

        scores = fit_unaware_propensity(obs)
        cutoff = float(np.quantile(scores, 0.80))

        # Apply the exact unaware score rule to observed and paired counterfactual worlds
        X_cols = ["asset_traj", "product_tenure", "tx_velocity"]
        X_obs = np.column_stack([np.ones(len(obs))] + [obs[c].to_numpy() for c in X_cols])
        beta, *_ = np.linalg.lstsq(X_obs, obs["rev_score"].to_numpy(), rcond=None)

        t_obs = ((X_obs @ beta) >= cutoff).astype(int)
        X0 = np.column_stack([np.ones(len(cf0))] + [cf0[c].to_numpy() for c in X_cols])
        X1 = np.column_stack([np.ones(len(cf1))] + [cf1[c].to_numpy() for c in X_cols])
        t_0 = ((X0 @ beta) >= cutoff).astype(int)
        t_1 = ((X1 @ beta) >= cutoff).astype(int)

        metrics = evaluate_policy(t_obs, obs, t_0, t_1)
        self.assertGreater(metrics["rung3_cf_gap"], 0.10)
        self.assertGreater(metrics["rate_A0"], metrics["rate_A1"])


if __name__ == "__main__":
    unittest.main()
