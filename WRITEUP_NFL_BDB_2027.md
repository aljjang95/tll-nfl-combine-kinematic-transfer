# Beyond the Stopwatch: 10Hz Combine Phase-Space Kinematics & Cross-Fitted Orthogonal DML for NFL Translation (v2.0)

**NFL Big Data Bowl 2027 — Open Track Submission**  
**Author**: Gyeongryeol Yang (TLL HOUSE)  
**Interactive Phase-Space Scouting Board**: `https://aljjang95.github.io/tll-nfl-combine-kinematic-transfer/`  
**Source Repository**: `https://github.com/aljjang95/tll-nfl-combine-kinematic-transfer` (MIT License)

## Executive Thesis: Why the Stopwatch Misallocates Draft Capital

Every spring in Indianapolis, NFL front offices anchor draft grades on scalar finish times: a `4.42s` 40-yard dash, a `6.92s` 3-cone drill, or a `4.18s` 20-yard shuttle. Yet scalar elapsed time collapses an entire continuous 2D Newtonian trajectory into its final boundary condition. Two prospects who cross the 3-cone laser gate in `6.95s` frequently arrive there through opposite biomechanical regimes:

1. **The Top-Speed Rounder (Round 1–2 Bust-Risk Archetype)**: Compensates for sluggish eccentric hip-sink braking (`-3.8 yd/s^2`) and a wide, drifting turn arc (`r_min = 1.42 yd`) with superior straight-line stride velocity between cones. In uncontested Combine spandex, wide arcs survive; against NFL press-man coverage or an offensive tackle's pass set, wide arcs surrender leverage.
2. **The Eccentric Plant Specialist (Day-3 Hidden Gem Archetype)**: Absorbs entry momentum inside three steps (`-7.1 yd/s^2`), locks a sub-yard centripetal cut radius (`r_min = 0.56 yd`), and fires rapid post-apex re-acceleration impulse, despite modest `4.54s` straight-line speed.

When front offices evaluate Combine-to-NFL translation using standard regression or gradient-boosted trees, two econometric failures distort scouting conclusions: **Selective MNAR Drill Skipping** (`>40%` of projected top-50 picks skip the 3-cone or 20-yard shuttle) and **Draft-Market Opportunity Confounding**. We resolve both via a leak-free, three-stage **10Hz Phase-Space + Multi-Split Neyman-Orthogonal Double Machine Learning (`DML`)** scouting architecture.

## Stage 1: Dropped-Frame Cubic-Hermite Resampler & Tikhonov-Regularized 9-Point Savitzky-Golay Kinematics

Raw 10Hz Next Gen Stats RFID coordinates $(x_t, y_t)$ ($\Delta t = 0.10\text{ s}$) exhibit occasional single/multi-frame RFID packet dropouts ($\Delta t = 0.20\text{ s}$) and $\sigma \approx 0.02\text{–}0.05\text{ yd}$ positional noise. Naive centered finite differences amplify RFID jitter by $1/\Delta t^2 = 100\times$ on acceleration.

1. **C1 Cubic-Hermite 10Hz Resampling**: Before applying fixed-stride convolution filters, irregular timestamps are checked for strict monotonicity and resampled onto an exact $\Delta t = 0.10\text{ s}$ grid via $C^1$ Cubic-Hermite interpolation (`< 0.08 yd/s` interior velocity error across simulated 2-frame RFID dropouts).
2. **Zero-Phase 9-Point Quartic Savitzky-Golay Projection**: We solve a symmetric 9-point quartic Vandermonde least-squares system (`window=9, poly_order=4`) with odd-symmetric boundary reflection, cutting acceleration RMSE by **>4.0x** vs. 3-point finite differences while preserving exact cubic translational motion to $<10^{-8}\text{ yd/s}^2$.
3. **Tikhonov-Regularized Continuous Curvature & Stabilized Re-Acceleration**: At sharp 180-degree cone plants where $\|\mathbf{v}(t)\| \to 0$, hard speed cutoffs create step discontinuities. We introduce smooth Tikhonov velocity regularization ($v_{\text{reg}}(t) = \sqrt{\|\mathbf{v}(t)\|^2 + v_0^2}$, $v_0 = 0.45\text{ yd/s}$):
   $$a_{\parallel}(t) = \frac{\mathbf{v}(t)\cdot\mathbf{a}(t)}{v_{\text{reg}}(t)}, \qquad a_{\perp}(t) = \frac{|v_x a_y - v_y a_x|}{v_{\text{reg}}(t)}, \qquad \kappa(t) = \frac{v_x a_y - v_y a_x}{v_{\text{reg}}(t)^3}$$
   and compute post-apex re-acceleration impulse via a stabilized 3-frame ($0.30\text{ s}$) acceleration gradient rather than noisy $\Delta t^{-3}$ third differences.

## Stage 2: Pattern-Stratified MNAR In-Fold Stopwatch Orthogonalization (`KRI`)

Real Combine cohorts exhibit severe Missing-Not-At-Random (`MNAR`) drill skipping: blue-chip prospects with fast 40-yard dashes selectively opt out of the 3-cone and shuttle. Dropping incomplete rows discards top draft prospects, while full-sample orthogonalization prior to cross-fitting leaks validation-fold projections.

Our `StopwatchOrthogonalizer` partitions athletes by their exact drill-availability bitmask $\mathcal{P} \subseteq \{t_{40}, t_{\text{3cone}}, t_{\text{shuttle}}\}$ and fits exact stratum-specific OLS nullspace projections **strictly inside each training fold** $I_k^c$:

$$\mathbf{\Phi}_{\perp, i} = \mathbf{\Phi}_i - \mathbf{S}_{\text{obs}, i}^\top \hat{\mathbf{B}}_{\mathcal{P}(i)}^{(-k)}, \qquad \text{KRI}_{ij} = \frac{\Phi_{\perp, ij}}{\hat{\sigma}_j^{(-k)}}$$

retaining **100% of Combine participants with zero `NaN` propagation** while ensuring exact machine-precision orthogonality ($|\rho| < 10^{-11}$) against universal 40-yard clocks.

## Stage 3: FWL-Consistent Dual-Estimand Multi-Split DML (Chernozhukov et al., Sec. 3.3)

By the Frisch-Waugh-Lovell (`FWL`) theorem, residualizing $\mathbf{D}$ on stopwatch clocks $\mathbf{S}$ alone does not guarantee post-nuisance orthogonality unless $\mathbf{S}$ and missingness indicators $\mathbf{M}$ are also included inside the nuisance control basis $\mathbf{X}$. Furthermore, conditioning on post-draft `Early-Career Snap Share` introduces collider/mediator bias (`Draft Pick -> Early Snaps <- Latent Coaching Grade`).

We eliminate `Early Snap Share` from controls, normalize NFL outcome $Y_i$ as **per-route / per-pass-rush-snap EPA above replacement**, include $(\mathbf{W}, \mathbf{S}_{\text{imp}}, \mathbf{M})$ in the in-fold ridge-spline nuisance basis (`max_oof_clock_corr < 0.08`), aggregate across $B$ random 5-fold splits via Chernozhukov median-split variance adjustment (`HC3` leverage-robust SEs), and report **two distinct causal estimands**:

1. **Estimand A — Total Biomechanical Transfer Effect** ($\mathbf{W}_{\text{pre}} = [\text{Position}, \text{BMI}, \text{Age}]$ + Clocks $\mathbf{S}$): Measures true physical translation of 10Hz Combine phase-space mechanics to NFL play-by-play efficiency.
2. **Estimand B — Draft-Market Inefficiency Alpha** ($\mathbf{W}_{\text{mkt}} = [\text{Draft Pick}, \text{Position}, \text{BMI}, \text{Age}]$ + Clocks $\mathbf{S}$): Measures surplus NFL value **unpriced by April draft position**, powering both **Day-3 Hidden Gem (`Pick >= 110`, high `KVA`)** and **Round 1–2 Bust-Risk (`Pick <= 64`, fast `40yd`, bottom-quartile `KVA`)** discovery. A permutation placebo falsification test confirms zero spurious transfer ($R^2_{\text{partial, OOF}} < 0.08$) under shuffled tracking signatures.

## Biomechanics-to-Coaching Drill Prescription Matrix

| Phase-Space Deficit Flagged by `KRI` | Position Impact | Underlying Mechanical Fault | Prescribed Offseason / Rookie-Camp Intervention |
| :--- | :--- | :--- | :--- |
| Low `eccentric_braking_decel` (`KRI < -0.8`) | WR / CB / RB | High center-of-mass entry; insufficient penultimate-step hip drop | **3-Step Eccentric Iso-Hold Decel Gates** + depth-drop penultimate shin-angle braking drills |
| Wide `min_turn_radius_yd` (`KRI > +0.8`) | EDGE / Slot WR | Outside cleat plant drifting outside hip projection; weak ankle inversion stiffness | **Hooped Sub-Yard Figure-8 Lean Drills** (`0.65 yd` cone hoop constraint) + isometric lateral ankle/adductor loading |
| Low `reaccel_jerk_impulse` (`KRI < -0.8`) | RB / LB / S | Excessive ground-contact dwell time (`> 0.24s`) at apex transition | **Reactive LED 180-Cut Re-Acceleration Sprints** emphasizing first-two-step horizontal force projection |
| Low `speed_retention_ratio` (`KRI < -0.8`) | TE / EDGE | Upright torso deflection during lateral plant causing momentum dump | **Resisted Lateral Tether Cut-and-Go** maintaining `45 deg` medial shin & torso lean angle |
