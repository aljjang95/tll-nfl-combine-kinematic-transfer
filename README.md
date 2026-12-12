# tll-nfl-combine-kinematic-transfer

**10Hz NFL Combine Deceleration-Jerk Phase-Space & Cross-Fitted Orthogonal DML Engine**  
Built for **NFL Big Data Bowl 2027** (`$100,000` Competition) by **Gyeongryeol Yang (TLL HOUSE)**.

- **Interactive Draft-Room Phase-Space Explorer**: `https://aljjang95.github.io/tll-nfl-combine-kinematic-transfer/`
- **Competition Writeup (`< 2,000` words)**: [`WRITEUP_NFL_BDB_2027.md`](WRITEUP_NFL_BDB_2027.md)

## Key Technical Contributions

1. **Zero-Phase 9-Point Quartic Savitzky-Golay 10Hz Kinematic Estimator** (`src/combine_dml/kinematic_dml.py`): Extracts analytical tangential acceleration $a_{\parallel}(t)$, centripetal lean load $a_{\perp}(t)$, signed curvature $\kappa(t)$, post-apex tangential jerk $J_{\parallel}(t)$, and the dimensionless **Braking Efficiency Index (`BEI`)** without causal phase lag or finite-difference RFID jitter amplification (`>4.0x` lower acceleration RMSE than 3-point centered finite differences).
2. **Stopwatch-Nullspace Orthogonal Projection (`StopwatchOrthogonalizer`)**: Projects 8D 10Hz phase-space signatures onto the exact nullspace of traditional stopwatch clocks (`[40yd, 3-cone, 20yd-shuttle]`), guaranteeing $|\rho| < 10^{-11}$ zero collinearity so scouts measure pure hidden tracking skill (`Kinematic Residual Index — KRI`).
3. **5-Fold Cross-Fitted Neyman-Orthogonal Double Machine Learning (`CrossFittedCombineDML`)**: Eliminates Draft-Capital & Early-Career Snap-Opportunity selection confounding with out-of-fold ridge-spline nuisance models and finite-sample **HC3** heteroskedasticity-robust confidence intervals.

## Quickstart & Deterministic Verification

```bash
python -W error -m unittest discover -s tests -v
```

All 8 deterministic mathematical, noise-suppression, nullspace-orthogonality, causal-recovery, and cleanroom security tests execute in `< 0.8s` using pure `numpy`.

## License

MIT License — Copyright (c) 2026 Gyeongryeol Yang (TLL HOUSE).

## Mathematical Formulation & Causal Identification Pipeline

| Stage | Mathematical Operator | Identification & Scouting Guarantee |
| :--- | :--- | :--- |
| **1. Zero-Phase 10Hz Savitzky-Golay Filtering** | Local degree-4 polynomial least-squares over $2M+1=9$ samples ($0.8\text{ s}$ window) | Exact analytical derivatives $(\dot{x}, \ddot{x}, \dddot{x})$ at $t_0$ with zero causal delay and $>4\times$ RMSE reduction vs centered finite differences |
| **2. Intrinsic Frenet-Serret Phase-Space** | $a_{\parallel} = \mathbf{a}\cdot\hat{\mathbf{t}},\; a_{\perp} = \|\mathbf{a} - a_{\parallel}\hat{\mathbf{t}}\|,\; \kappa = \frac{\dot{x}\ddot{y}-\dot{y}\ddot{x}}{(\dot{x}^2+\dot{y}^2)^{3/2}}$ | Separates straight-line burst from high-lean curvilinear deceleration and post-apex re-acceleration jerk $J_{\parallel}$ |
| **3. Stopwatch Nullspace Projection (`KRI`)** | $\tilde{\mathbf{Z}} = (\mathbf{I} - \mathbf{S}(\mathbf{S}^\top\mathbf{S})^{+}\mathbf{S}^\top)\mathbf{Z}$ | Guarantees exact linear orthogonality ($|\rho| < 10^{-11}$) against 40-yard dash, 3-cone, and 20-yard shuttle clocks |
| **4. 5-Fold Cross-Fitted Orthogonal DML** | $\hat{\theta} = (\tilde{\mathbf{T}}^\top\tilde{\mathbf{T}})^{-1}\tilde{\mathbf{T}}^\top\tilde{\mathbf{Y}}$ on out-of-fold residuals with HC3 covariance | Debiases Draft-Pick & Snap-Share confounding at $\sqrt{N}$ parametric convergence rates |

## Repository Structure

| Path | Description |
| :--- | :--- |
| `src/combine_dml/kinematic_dml.py` | Complete NumPy implementation of 9-pt quartic Savitzky-Golay kinematics, `StopwatchOrthogonalizer`, and `CrossFittedCombineDML` |
| `tests/` | 8 deterministic mathematical, noise-suppression, nullspace-orthogonality, and causal-recovery unit tests |
| `WRITEUP_NFL_BDB_2027.md` | Full competition research paper, ablation tables, and NFL draft-room scouting interpretation |
| `index.html` | Interactive browser 10Hz phase-space & Braking Efficiency Index (`BEI`) explorer |
