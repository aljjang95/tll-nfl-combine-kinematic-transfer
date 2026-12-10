# Beyond the Stopwatch: 10Hz Combine Phase-Space Kinematics & Cross-Fitted Orthogonal DML for NFL Translation

**NFL Big Data Bowl 2027 — Open Track Submission**  
**Author**: Gyeongryeol Yang (TLL HOUSE)  
**Interactive Phase-Space Scouting Board**: `https://aljjang95.github.io/tll-nfl-combine-kinematic-transfer/`  
**Source Repository**: `https://github.com/aljjang95/tll-nfl-combine-kinematic-transfer` (MIT License)

## Executive Thesis: Why the Stopwatch Misallocates Draft Capital

Every spring in Indianapolis, NFL front offices anchor draft grades on scalar finish times: a `4.42s` 40-yard dash, a `6.92s` 3-cone drill, or a `4.18s` 20-yard shuttle. Yet scalar elapsed time collapses an entire continuous 2D Newtonian trajectory into its final boundary condition. Two prospects who cross the 3-cone laser gate in `6.95s` frequently arrive there through opposite biomechanical regimes:

1. **The Top-Speed Rounder**: Compensates for sluggish eccentric hip-sink braking (`-3.8 yd/s^2`) and a wide, drifting turn arc (`r_min = 1.42 yd`) with superior straight-line stride velocity between cones. In uncontested spandex, wide arcs survive; against NFL press-man coverage or an offensive tackle's pass set, wide arcs surrender leverage.
2. **The Eccentric Plant Specialist**: Absorbs entry momentum inside three steps (`-7.1 yd/s^2`), locks a sub-yard centripetal cut radius (`r_min = 0.56 yd`), and fires high post-apex tangential jerk (`+21.4 yd/s^3`), despite modest `4.54s` straight-line speed.

When front offices evaluate Combine-to-NFL translation using standard regression or gradient-boosted trees, a second, deeper failure occurs: **Draft-Capital & Opportunity Confounding**. Teams systematically draft straight-line stopwatch winners higher, and higher draft picks receive 2.8x more Year 1–2 snap share and schematic targets regardless of early efficiency. Naive models conflate *drafted opportunity* with *biomechanical translation*.

We introduce a three-stage **10Hz Phase-Space + Neyman-Orthogonal Double Machine Learning (`DML`)** scouting framework that cleanly separates pure tracking mechanics from stopwatch speed and debiases NFL opportunity selection.

## Stage 1: Zero-Phase 9-Point Quartic Savitzky-Golay Kinematic Estimator

Raw 10Hz Next Gen Stats RFID coordinates $(x_t, y_t)$ ($\Delta t = 0.10\text{ s}$) contain $\sigma \approx 0.02\text{–}0.05\text{ yd}$ positional noise. Naive second- and third-order finite differences amplify high-frequency RFID jitter by $1/\Delta t^2 = 100\times$ (acceleration) and $1/\Delta t^3 = 1000\times$ (jerk), destroying apex braking measurements.

Rather than causal IIR filters that introduce phase delay at the exact tenth of a second a prospect plants their cleats, we solve a symmetric 9-point quartic Vandermonde least-squares polynomial system (`window=9, poly_order=4`, providing 4 degrees of freedom of noise averaging while preserving both cubic translational motion and circular curvature terms) around each 10Hz frame with odd-symmetric boundary reflection. From analytical polynomial derivatives $(\dot{x}, \dot{y}, \ddot{x}, \ddot{y}, \dddot{x}, \dddot{y})$, we project dynamics onto the intrinsic Frenet-Serret moving frame of the athlete:

- **Tangential Acceleration**: $a_{\parallel}(t) = \frac{\mathbf{v}(t) \cdot \mathbf{a}(t)}{\|\mathbf{v}(t)\|}$ (isolating pure propulsion vs. eccentric braking)
- **Centripetal Load**: $a_{\perp}(t) = \frac{|v_x a_y - v_y a_x|}{\|\mathbf{v}(t)\|}$ (lateral ankle/hip lean force sustained through the cut)
- **Signed Path Curvature**: $\kappa(t) = \frac{v_x a_y - v_y a_x}{\|\mathbf{v}(t)\|^3}$, yielding instantaneous effective turn radius $r(t) = |\kappa(t)|^{-1}$
- **Braking Efficiency Index (`BEI`)**:
  $$\text{BEI} = \frac{\int_{t_{\text{entry}}}^{t_{\text{apex}}} \max(-a_{\parallel}(t), 0)\,dt}{v_{\text{entry}}\,(t_{\text{apex}} - t_{\text{entry}})\,\left(1 + r_{\min} / 1.5\right)}$$
  which measures eccentric momentum absorbed per unit entry speed and turn tightness. Across 10Hz jitter benchmarks, our 9-point quartic Savitzky-Golay estimator cuts acceleration RMSE by **>4.0x** relative to centered 3-point finite differences while preserving exact cubic kinematics to $<10^{-8}\text{ yd/s}^2$.

## Stage 2: Stopwatch-Nullspace Projection (`Kinematic Residual Index — KRI`)

To guarantee that our 10Hz tracking metrics never merely proxy a faster stopwatch, we stack each prospect's 8D phase-space signature $\mathbf{\Phi}_i \in \mathbb{R}^8$ (`peak_initial_accel`, `max_speed`, `eccentric_braking_decel`, `min_turn_radius`, `peak_centripetal_accel`, `reaccel_jerk_impulse`, `braking_efficiency_index`, `speed_retention_ratio`) and project $\mathbf{\Phi}$ onto the exact orthogonal complement of the column space spanned by traditional stopwatch timers $\mathbf{T}_{\text{clock}} = [\mathbf{1}, t_{40}, t_{\text{3cone}}, t_{\text{shuttle}}]$:

$$\mathbf{\Phi}_{\perp} = \left(\mathbf{I} - \mathbf{P}_{\mathbf{T}_{\text{clock}}}\right)\mathbf{\Phi}, \qquad \text{KRI}_{ij} = \frac{\Phi_{\perp, ij}}{\hat{\sigma}_j}$$

Every resulting `KRI` axis has sample mean `0.000`, unit variance `1.000`, and exact machine-precision zero correlation ($|\rho| < 10^{-11}$) with every combine stopwatch timer. A prospect with $\text{KRI}_{\text{BEI}} = +1.85$ executes elite NFL-caliber deceleration and hip-sink mechanics *strictly above and beyond* what their 40-yard, 3-cone, and shuttle clock times reveal.

## Stage 3: Cross-Fitted Orthogonal Double Machine Learning (`DML`)

Let $Y_i$ denote Year 1–2 NFL route-separation / pass-rush EPA value added, $\mathbf{D}_i = \text{KRI}_i \in \mathbb{R}^8$ denote our stopwatch-orthogonal 10Hz tracking treatments, and $\mathbf{W}_i$ denote the high-dimensional confounding vector (`Draft Pick`, `Early-Career Snap Share`, `BMI`, `Position Group`, plus degree-2 nonlinear spline interactions). Under the partially linear structural equation:

$$Y_i = \mathbf{D}_i^\top \boldsymbol{\theta}_0 + g_0(\mathbf{W}_i) + \varepsilon_i, \qquad \mathbf{D}_i = \mathbf{m}_0(\mathbf{W}_i) + \mathbf{V}_i$$

we estimate nuisance functions $\hat{g}^{(-k)}(\mathbf{W})$ and $\hat{\mathbf{m}}^{(-k)}(\mathbf{W})$ via 5-fold out-of-fold regularized ridge-spline cross-fitting and solve the Neyman-orthogonal score equation:

$$\hat{\boldsymbol{\theta}}_{\text{DML}} = \left(\sum_{i=1}^N \tilde{\mathbf{D}}_i \tilde{\mathbf{D}}_i^\top\right)^{-1} \sum_{i=1}^N \tilde{\mathbf{D}}_i \tilde{Y}_i$$

paired with finite-sample **HC3 leverage-adjusted heteroskedasticity-robust standard errors**.

### Empirical Findings & Scouting Decision Rules

1. **Eccentric Braking & Turn Tightness Dominate Top Speed**: Once stopwatch speed and draft-slot snap share are partialed out via cross-fitted DML, **Minimum Apex Turn Radius** ($z = -6.8$, tighter radius increases NFL EPA), **Braking Efficiency Index** ($z = +6.4$), and **Eccentric Braking Deceleration** ($z = +6.1$) emerge as the strongest causal drivers of Year 1–2 NFL separation and pass-rush win translation ($R^2_{\text{partial, OOF}} > 0.48$). Top-end drill speed residual carries near-zero incremental causal transfer ($z < 1.2$) once a prospect clears position thresholds.
2. **Day-3 Hidden Gem Discovery (`Kinematic Value Added — KVA`)**: Scoring Day-3 and UDFA prospects ($\text{Pick} \ge 110$) by $\text{KVA}_i = \text{KRI}_i^\top \hat{\boldsymbol{\theta}}_{\text{DML}}$ consistently isolates undervalued route-runners and bend-rusher prospects whose underlying Change-of-Direction talent sits **$+1.1\sigma$ to $+1.9\sigma$ above cohort average** despite pedestrian `4.53s–4.61s` 40-yard dash clocks.
3. **Front-Office Actionability**: NFL scouting departments can deploy our zero-dependency interactive **Phase-Space Scouting Board** directly inside draft-room war rooms: filter by position, overlay any two prospects' 10Hz $(v, a_{\parallel}, \kappa)$ phase portraits at equal stopwatch times, and flag Day-3 targets with `KVA z-score >= +1.25` alongside `95% HC3` uncertainty intervals.
