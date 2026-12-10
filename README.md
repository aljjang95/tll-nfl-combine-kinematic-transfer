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
