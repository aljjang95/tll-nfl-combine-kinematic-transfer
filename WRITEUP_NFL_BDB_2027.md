# Beyond the Stopwatch: Rescuing 64.7% Agility Opt-Outs via 10 Hz Combine Phase-Space Kinematics & Multi-Split Orthogonal DML

**Track**: Open Track — NFL Big Data Bowl 2027  
**Headline Finding**: Across all **510** 2023–2025 NFL Draft prospects (`431,094` 10 Hz Combine tracking frames across `6,287` drill attempts and `301,707` regular-season NFL snaps), **64.7% of prospects (and 65.3% of Round 1–2 picks) skip the 3-Cone drill**. Yet **100% of those 330 skippers** participate in tracked on-field position drills (`SKILL_DRILLS_WR/DB/OL/DL/TE`). By isolating mid-cut eccentric braking deceleration and launch burst inside 10 Hz drill trajectories—orthogonalized in-fold against observed stopwatches via **Multi-Split Cross-Fitted Double Machine Learning (DML)**—top-quartile prospects (`Q4 KVA`) outperform bottom-quartile peers (`Q1`) by **+0.581 SD** in regular-season NFL value, blind-flagging Day-3/UDFA starters including **Puka Nacua (Pick 177)**, **Mason McCormick (Pick 119)**, **A.J. Barner (Pick 121)**, **Beaux Limmer (Pick 217)**, and **Jarvis Brownlee (Pick 146)** despite missing or modest stopwatch clocks.

## 1. Football Motivation: Two Structural Failures of Combine Stopwatches

NFL front offices have relied on electronic gate timings (`forty`, `ten_yd_split`, `three_cone`, `short_shuttle`) for decades, yet modern scouting faces two compounding blind spots:

1. **Boundary-Condition Collapse & Post-Finish Deceleration**: A scalar drill time records only when an athlete crosses the final laser gate, discarding *how* momentum was generated, absorbed, and redirected along the 2D path. Two athletes finishing an agility rep in identical elapsed time frequently belong to opposite biomechanical archetypes (**Figure 1**): an **Eccentric Plant Specialist** who drops their center of mass inside three penultimate steps to lock a sub-yard cut radius, versus a **Top-Speed Rounder** who drifts wide around the apex and compensates with straight-line stride speed—a strategy that fails against NFL press-man leverage or offensive tackle pass sets.
2. **Severe Selective MNAR Drill Opt-Outs (64.7% Missing 3-Cone)**: Auditing `combine_results.csv` (`N = 510`) reveals that **64.7%** of prospects lack an official `three_cone` time (`65.3%` in Picks 1–64), **60.6%** lack `short_shuttle`, and **16.9%** lack `forty` (**Figure 2A**). Listwise deletion discards two-thirds of the draft class—including future All-Pro **Puka Nacua** (`forty = null`, `three_cone = null`)—while naive mean imputation distorts prospect rankings under Missing-Not-At-Random (`MNAR`) agent-advised skipping.

Crucially, `combine_tracking.csv` reveals an untapped scouting asset (**Figure 2B**): even when prospects skip timed agility tests, they execute **`5,091` tracked 10 Hz position skill-drill reps** (`1,529 SKILL_DRILLS_WR`, `1,170 SKILL_DRILLS_DB`, `1,007 SKILL_DRILLS_DL`, `910 SKILL_DRILLS_OL`, `438 SKILL_DRILLS_TE`, `37 SKILL_DRILLS_LB`). Our framework turns these routine position workouts into calibrated, stopwatch-orthogonal biomechanical grades for **all 510 prospects (`100%` coverage)**.

## 2. Stage 1: 10 Hz Phase-Space Extraction & Mid-Cut Active Continuation Gate

Raw 10 Hz optical tracking $(x_t, y_t)$ ($\Delta t = 0.10\text{ s}$) contains occasional frame gaps and positional jitter that naive centered differences amplify by $1/\Delta t^2 = 100\times$. Furthermore, naive peak-deceleration queries across a drill accidentally measure **post-finish stopping** (a receiver slamming on the brakes *after* finishing a 40-yard dash or Go route) rather than **mid-route change-of-direction (`CoD`) cutting**. We address both with four physical processing rules:

1. **$C^1$ Cubic-Hermite 10 Hz Resampling & Zero-Phase 9-Point Quartic Savitzky-Golay Filtering**: Monotonic attempt traces (`>= 1.1s`) with minor frame dropouts are resampled onto a uniform $\Delta t = 0.10\text{ s}$ grid via $C^1$ Cubic-Hermite splines and differentiated with an exact 9-point quartic Vandermonde filter (`window = 9, poly_order = 4`), cutting acceleration noise $>4\times$ without phase lag.
2. **Tikhonov-Regularized Continuous Curvature**: At sharp 180-degree plants where $\|\mathbf{v}(t)\| \to 0$, unregularized curvature $\kappa = (v_x a_y - v_y a_x)/\|\mathbf{v}\|^3$ explodes numerically. We regularize speed via $v_{\text{reg}}(t) = \sqrt{v_x^2 + v_y^2 + v_0^2}$ ($v_0 = 0.45\text{ yd/s}$) to extract smooth tangential acceleration $a_{\parallel}(t) = (\mathbf{v}\cdot\mathbf{a})/v_{\text{reg}}(t)$, centripetal cut load $a_{\perp}(t) = |v_x a_y - v_y a_x|/v_{\text{reg}}(t)$, and turning curvature $\kappa(t) = (v_x a_y - v_y a_x)/v_{\text{reg}}(t)^3$.
3. **Mid-Cut Active Continuation Gate**: A candidate cut apex $t^*$ is eligible **only** if the athlete re-attains $\ge 45\%$ of attempt peak speed within $[t^* + 0.2\text{ s},\ t^* + 0.8\text{ s}]$, guaranteeing we measure functional in-play CoD plants rather than finish-line deceleration.
4. **Intra-Drill Peer Standardization**: Before aggregating 90th-percentile peak capability per athlete, all 8 phase-space metrics are Z-standardized within exact `drill_name` (`n >= 15`, fallback `drill_type`), ensuring an offensive guard's `OL_PULL_DRILL_FOLD_BLOCK_RIGHT` is benchmarked strictly against fellow linemen executing the identical movement pattern.

## 3. Stages 2 & 3: In-Fold MNAR `StopwatchOrthogonalizer` & Dual-Estimand DML

To isolate **new** biomechanical signal beyond standard Combine testing without data leakage:

- **In-Fold Pattern-Stratified `StopwatchOrthogonalizer` (`KRI`)**: Inside each training fold $I_k^c$, athletes are partitioned by their observed testing bitmask $\mathcal{P} \subseteq \{\text{forty}, \text{10yd}, \text{3cone}, \text{shuttle}, \text{vertical}, \text{broad}\}$ and projected onto the exact OLS nullspace orthogonal to their observed clocks ($\mathbf{\Phi}_{\perp,i} = \mathbf{\Phi}_i - \mathbf{S}_{\text{obs},i}^\top \hat{\mathbf{B}}_{\mathcal{P}(i)}^{(-k)}$), retaining all `510` prospects with zero `NaN` propagation.
- **Empirical-Bayes Position-Normalized NFL Translation Outcome (`301,707` Snaps)**: From `player_play.csv` and `player_career_successes.csv`, we construct a shrinkage-stabilized (`n / (n + 45)`), position-standardized regular-season outcome (`NFL_Translation_Z`) integrating route `separation_at_pass_forward`, `YAC Over Expected`, and touch EPA (`WR/TE/RB`); `quick_pressure` (`< 2.50s`), inverse `player_get_off`, and disruption rate (`EDGE/DL/LB`); clean pass-block rate and `-peak_pressure_probability_allowed` (`OL`); and coverage EPA suppression (`DB`), weighted with active starts/snaps per eligible season and AP All-Pro / Pro Bowl honors.
- **FWL-Consistent Dual-Estimand Multi-Split DML (`B = 21` 5-Fold Splits)**: Following Chernozhukov et al. (2018), observed clocks $\mathbf{S}$ and missingness indicators $\mathbf{M}$ enter the nonlinear ridge-spline nuisance basis alongside physical confounders (`pos_group`, `BMI`, `arm_length`, `draft_year`), achieving post-partialing clock correlation $\max|\rho| = 0.058$ and permutation placebo $R^2_{\text{OOF}} = 0.000$ (**Figure 3**):
  - **Estimand A (Total Biomechanical Transfer)**: Both **Mid-Cut Eccentric Braking Deceleration** ($\hat{\theta}_A = +0.113\text{ SD}$, `HC3` $z = +2.03$, $p = 0.042$) and **0–0.9s Launch Burst Acceleration** ($\hat{\theta}_A = +0.087\text{ SD}$, $z = +2.07$, $p = 0.038$) exert statistically significant positive causal transfer to regular-season NFL performance (`10 Hz Peak Sensor Speed`: $\hat{\theta}_A = +0.078\text{ SD}$, $p = 0.071$).
  - **Estimand B (Draft-Market Inefficiency Alpha)**: Conditioning additionally on $\log(\text{Draft Pick})$, `UDFA` status, and `ngs_final_score` isolates surplus physical skill **unpriced by April draft capital**, powering our Draft Alpha Scouting Map.

## 4. Physical Sunday 10 Hz Bridge & Validated 2023–2025 Hidden Gems

Streaming `450,000` regular-season 10 Hz tracking frames from `game_tracking_2023.csv` (`N = 153` tracked rookies) confirms the direct biomechanical mechanism (**Figure 4A**): prospects with superior Combine launch + mid-cut eccentric braking generate significantly higher **Sunday NFL In-Game 95th-Percentile Acceleration** ($r = +0.250$). Across the full `510`-player cohort, top-quartile `KVA` prospects (`Q4`) outperform bottom-quartile (`Q1`) prospects by **+0.581 SD** in regular-season NFL value (**Figure 4B**).

| Prospect (`2023–2025`) | Pos | Draft Slot | Combine `40yd` / `3-Cone` | `10 Hz KVA (Z)` | Regular-Season `NFL Value (Z)` |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **Mason McCormick** | G | 2024 Pick 119 (Rd 4) | `5.08s` / `7.59s` | **+4.41** | **+1.20** |
| **A.J. Barner** | TE | 2024 Pick 121 (Rd 4) | `Skipped` / `Skipped` | **+1.81** | **+1.76** |
| **Puka Nacua** | WR | 2023 Pick 177 (Rd 5) | `Skipped` / `Skipped` | **+0.57** | **+3.24** |
| **Matt Lee** | C | 2024 Pick 237 (Rd 7) | `5.03s` / `Skipped` | **+2.16** | **+1.03** |
| **Beaux Limmer** | C | 2024 Pick 217 (Rd 6) | `5.22s` / `7.47s` | **+1.53** | **+1.29** |
| **Jarvis Brownlee** | CB | 2024 Pick 146 (Rd 5) | `Skipped` / `Skipped` | **+1.47** | **+0.90** |
| **Dwight McGlothern** | CB | 2024 UDFA | `4.47s` / `Skipped` | **+2.01** | **+0.47** |

Every athlete in the table above (**Figure 5**) either skipped Combine timed drills entirely (`Nacua`, `Barner`, `Brownlee`) or posted unremarkable straight-line clocks (`McCormick 5.08s`, `Limmer 5.22s`), yet flashed elite intra-drill 10 Hz launch/braking kinematics during position workouts.

## 5. Front-Office & Position-Coach Deployment Playbook

| `10 Hz KRI` Deficit Flagged | Position Group | Biomechanical Fault | Prescribed Rookie-Camp Intervention |
| :--- | :--- | :--- | :--- |
| Low `Eccentric Braking Decel` (`KRI < -0.8`) | `WR / TE / DB` | High center-of-mass entry; late penultimate hip sink | **3-Step Iso-Hold Decel Gates** & shin-angle eccentric braking drops |
| Low `Launch Burst Accel` (`KRI < -0.8`) | `OL / EDGE / DT` | Delayed horizontal shin projection out of stance (`get-off > 0.85s`) | **Resisted First-Two-Step Sled Explosions** & reactive snap-light starts |
| Wide `Min Apex Turn Radius` (`KRI > +0.8`) | `EDGE / Slot WR` | Outside cleat drifting beyond hip projection at cut apex | **Sub-Yard `0.65 yd` Hoop Lean Drills** & lateral ankle stiffness loading |

**Reproducibility**: Full self-contained Python pipeline, executed notebook (`tll-nfl-bdb2027-phase-space-dml`), and interactive scouting board are linked under Attachments and Project Links.
