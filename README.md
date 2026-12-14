# Causal Fairness & Constrained Empirical Welfare Audit Simulator

Synthetic Structural Causal Model (`SCM`) simulation illustrating why standard banking fairness heuristics fail under historical behavioral proxies—and how causal deconfounding under a commercial contact budget improves **consumer welfare** while minimizing **Pearl Rung 3 counterfactual disparity**.

---

## Core Failure Modes Illustrated
1. **Fairness Through Unawareness Fails:** Simply dropping the protected attribute `A` still leaves dense historical proxies (`asset_traj`, `product_tenure`, `tx_velocity`) encoding prior structural exclusion. Under a 20% commercial contact cap (`Unaware Profit`), the historically underrepresented cohort (`A = 1`) is targeted only **`5.84%`** of the time vs. **`27.65%`** for `A = 0` (`Rung 3` counterfactual flip rate = `0.2155`).
2. **Rung 1 Observational Parity vs. Rung 3 Counterfactual Reality:** Separate group thresholds (`Rung-1 Parity`) enforce zero demographic parity gap (`0.0001`), yet still yield residual counterfactual decision flips (`0.0105`).
3. **Causal-Deconfounded Constrained Empirical Welfare Maximization (`Causal EWM`):** Residualizing proxy shifts along causal structure and optimizing net consumer welfare within the `20%` contact cap lowers the `Rung 3` counterfactual flip rate nearly 5x vs. Rung-1 parity (`0.0022`) while lifting mean consumer welfare (`0.5395` vs. `0.4991` under myopic profit).

---

## Synthetic Audit Output (`n = 4,000`, `20%` Contact Budget)

| Policy | Contact Rate | Mean Revenue | Mean Welfare | Rate (`A=0`) | Rate (`A=1`) | Rung-1 DP Gap | Rung-3 CF Flip Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Unaware Profit** | 0.2000 | **16.41** | 0.4991 | 0.2765 | 0.0584 | 0.2180 | 0.2155 |
| **Rung-1 Parity** | 0.2003 | 15.61 | **0.5398** | 0.2002 | 0.2003 | **0.0001** | 0.0105 |
| **Causal EWM** | 0.2000 | 15.61 | 0.5395 | 0.2010 | 0.1981 | 0.0029 | **0.0022** |

![Consumer Welfare vs Rung 3 Counterfactual Disparity](assets/fairness_welfare_tradeoff.png)

---

## Repository Structure
- `src/scm_credit.py` — Synthetic SCM data generator producing paired observational and counterfactual (`do(A=0)` vs. `do(A=1)`) cohorts along with Rung 1 / Rung 3 / welfare evaluators.
- `run_audit.py` — Compares `Unaware Profit`, `Rung-1 Parity`, and `Causal EWM`, exports `results/audit_metrics.csv`, and generates `assets/fairness_welfare_tradeoff.png`.
- `tests/test_scm_audit.py` — Unit tests verifying proxy leakage under unawareness.

## Quickstart
```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
python run_audit.py
```

---

### Methodological References
- Kusner, M. J., Loftus, J., Russell, C., & Silva, R. (2017). *Counterfactual Fairness*. NeurIPS.
- Silva, R. (2024). *Counterfactual Fairness is Not Demographic Parity, and Other Observations*. `arXiv:2402.02663`.
- Sun, L. (2026). *Empirical Welfare Maximization with Constraints*. *Journal of Econometrics*, 253, 106169 (`arXiv:2103.15298v3`).
- Tsirtsis, S., & Gomez-Rodriguez, M. (2023). *Finding Counterfactually Optimal Action Sequences in Continuous State Spaces*. NeurIPS (`arXiv:2306.03929`).
