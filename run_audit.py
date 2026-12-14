"""
Compare targeting policies in a synthetic CLCM banking Structural Causal Model:
  1. Myopic Revenue Top-20% (Unaware — drops protected attribute A)
  2. Rung 1 Observational Parity Re-weighted Top-20% (group quotas on raw score)
  3. Constrained Empirical Welfare Maximization (residualized causal welfare under 20% budget cap)
"""

from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from src.scm_credit import evaluate_policy, simulate_population

OUT_DIR = Path(__file__).resolve().parent


def _load_font(size: int, bold: bool = False):
    candidates = (
        ["C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/georgiab.ttf"]
        if bold
        else ["C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/georgia.ttf"]
    )
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def render_tradeoff_chart(df: pd.DataFrame, out_path: Path):
    """Render side-by-side comparison of Mean Welfare Gain vs. Rung 3 Counterfactual Unfairness."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    W, H = 940, 480
    img = Image.new("RGB", (W, H), "#ffffff")
    draw = ImageDraw.Draw(img)

    f_title = _load_font(20, bold=True)
    f_sub = _load_font(13, bold=False)
    f_axis = _load_font(12, bold=True)
    f_tick = _load_font(12, bold=False)

    draw.text(
        (50, 22),
        "Policy Audit: Consumer Welfare vs. Rung 3 Counterfactual Disparity",
        fill="#111827",
        font=f_title,
    )
    draw.text(
        (50, 50),
        "Synthetic longitudinal banking SCM (20% commercial contact cap; n = 4,000)",
        fill="#4b5563",
        font=f_sub,
    )

    left, top, right, bottom = 85, 105, 885, 395
    draw.line([(left, bottom), (right, bottom)], fill="#374151", width=2)
    draw.line([(left, top), (left, bottom)], fill="#374151", width=2)

    policies = df["policy"].tolist()
    welfare_vals = df["mean_welfare"].tolist()
    cf_vals = df["rung3_cf_gap"].tolist()
    max_y = max(max(welfare_vals), max(cf_vals)) * 1.22

    for k in range(5):
        yv = max_y * k / 4.0
        yp = int(bottom - (yv / max_y) * (bottom - top))
        draw.line([(left, yp), (right, yp)], fill="#e5e7eb", width=1)
        draw.text((28, yp - 7), f"{yv:.2f}", fill="#4b5563", font=f_tick)

    group_w = (right - left) / len(policies)
    bar_w = 56
    for idx, (pol, wv, cfv) in enumerate(zip(policies, welfare_vals, cf_vals)):
        cx = left + (idx + 0.5) * group_w
        h_w = int((wv / max_y) * (bottom - top))
        x1_w, x2_w = int(cx - bar_w - 6), int(cx - 6)
        draw.rectangle([x1_w, bottom - h_w, x2_w, bottom], fill="#1d4ed8")
        draw.text((x1_w + 8, bottom - h_w - 18), f"{wv:.3f}", fill="#1d4ed8", font=f_tick)

        h_c = int((cfv / max_y) * (bottom - top))
        x1_c, x2_c = int(cx + 6), int(cx + bar_w + 6)
        draw.rectangle([x1_c, bottom - h_c, x2_c, bottom], fill="#b91c1c")
        draw.text((x1_c + 8, bottom - h_c - 18), f"{cfv:.3f}", fill="#b91c1c", font=f_tick)

        draw.text((int(cx - len(pol) * 3.2), bottom + 14), pol, fill="#111827", font=f_axis)

    draw.rectangle([605, 92, 621, 108], fill="#1d4ed8")
    draw.text((629, 92), "Mean Welfare (higher = better)", fill="#1d4ed8", font=f_tick)
    draw.rectangle([605, 116, 621, 132], fill="#b91c1c")
    draw.text((629, 116), "Rung 3 CF Flip Rate (lower = fairer)", fill="#b91c1c", font=f_tick)

    img.save(out_path)


def _design_proxies(df: pd.DataFrame) -> np.ndarray:
    return np.column_stack(
        [
            np.ones(len(df)),
            df["asset_traj"].to_numpy(),
            df["product_tenure"].to_numpy(),
            df["tx_velocity"].to_numpy(),
        ]
    )


def main():
    sim = simulate_population(n=4000, seed=123)
    obs, cf0, cf1 = sim["obs"], sim["cf_a0"], sim["cf_a1"]
    budget = 0.20

    # 1. Unaware Myopic Profit Policy (drops A, trains OLS on proxy features)
    X_obs = _design_proxies(obs)
    X_0 = _design_proxies(cf0)
    X_1 = _design_proxies(cf1)
    beta_rev, *_ = np.linalg.lstsq(X_obs, obs["rev_score"].to_numpy(), rcond=None)
    score_unaware = X_obs @ beta_rev
    cut_unaware = float(np.quantile(score_unaware, 1.0 - budget))
    t_unaware_obs = (score_unaware >= cut_unaware).astype(int)
    t_unaware_0 = ((X_0 @ beta_rev) >= cut_unaware).astype(int)
    t_unaware_1 = ((X_1 @ beta_rev) >= cut_unaware).astype(int)

    # 2. Rung 1 Observational Demographic Parity (separate within-group 20% cutoffs on raw proxy score)
    A = obs["A"].to_numpy()
    cut_0 = float(np.quantile(score_unaware[A == 0], 1.0 - budget))
    cut_1 = float(np.quantile(score_unaware[A == 1], 1.0 - budget))
    t_dp_obs = np.where(A == 0, score_unaware >= cut_0, score_unaware >= cut_1).astype(int)
    # Under counterfactual do(A=0) vs do(A=1), the group-specific threshold still flips individuals
    t_dp_0 = ((X_0 @ beta_rev) >= cut_0).astype(int)
    t_dp_1 = ((X_1 @ beta_rev) >= cut_1).astype(int)

    # 3. Causal-Deconfounded Constrained EWM (residualizes proxy shift along A, selects top 20% welfare)
    # Estimate conditional proxy expectation given A to recover causal merit proxy residuals
    X_deconf = np.column_stack([np.ones(len(obs)), obs["A"].to_numpy()])
    proxy_mat = np.column_stack(
        [obs["asset_traj"].to_numpy(), obs["product_tenure"].to_numpy(), obs["tx_velocity"].to_numpy()]
    )
    B_a, *_ = np.linalg.lstsq(X_deconf, proxy_mat, rcond=None)
    resid_obs = proxy_mat - X_deconf @ B_a

    # Fit welfare predictor on deconfounded proxy residuals + A
    W_design_obs = np.column_stack([np.ones(len(obs)), resid_obs, obs["A"].to_numpy()])
    gamma_w, *_ = np.linalg.lstsq(W_design_obs, obs["tau_welfare"].to_numpy(), rcond=None)

    def _ewm_score(df: pd.DataFrame, penalize_a: bool = True) -> np.ndarray:
        xa = np.column_stack([np.ones(len(df)), df["A"].to_numpy()])
        pm = np.column_stack(
            [df["asset_traj"].to_numpy(), df["product_tenure"].to_numpy(), df["tx_velocity"].to_numpy()]
        )
        res = pm - xa @ B_a
        # Evaluate invariant counterfactual welfare score net of direct A shift for fairness control
        a_col = np.zeros(len(df)) if penalize_a else df["A"].to_numpy()
        w_des = np.column_stack([np.ones(len(df)), res, a_col])
        return w_des @ gamma_w

    ewm_obs = _ewm_score(obs, penalize_a=True)
    cut_ewm = float(np.quantile(ewm_obs, 1.0 - budget))
    t_ewm_obs = (ewm_obs >= cut_ewm).astype(int)
    t_ewm_0 = (_ewm_score(cf0, penalize_a=True) >= cut_ewm).astype(int)
    t_ewm_1 = (_ewm_score(cf1, penalize_a=True) >= cut_ewm).astype(int)

    records = [
        {"policy": "Unaware Profit", **evaluate_policy(t_unaware_obs, obs, t_unaware_0, t_unaware_1)},
        {"policy": "Rung-1 Parity", **evaluate_policy(t_dp_obs, obs, t_dp_0, t_dp_1)},
        {"policy": "Causal EWM", **evaluate_policy(t_ewm_obs, obs, t_ewm_0, t_ewm_1)},
    ]
    df_out = pd.DataFrame(records)
    res_dir = OUT_DIR / "results"
    res_dir.mkdir(exist_ok=True)
    df_out.to_csv(res_dir / "audit_metrics.csv", index=False)
    render_tradeoff_chart(df_out, OUT_DIR / "assets" / "fairness_welfare_tradeoff.png")
    print(df_out.to_string(index=False))


if __name__ == "__main__":
    main()
