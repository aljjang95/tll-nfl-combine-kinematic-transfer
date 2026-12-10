"""
10Hz Combine Deceleration-Jerk Phase-Space & Cross-Fitted Orthogonal DML Engine
===============================================================================
Built by TLL HOUSE (Gyeongryeol Yang) for NFL Big Data Bowl 2027.

Mathematical Architecture
-------------------------
1. Zero-Phase 7-Point Quartic Savitzky-Golay Kinematic State Estimator (10Hz RFID):
   Recovers smooth velocity v(t), tangential/centripetal acceleration (a_tan, a_lat),
   signed curvature kappa(t), eccentric Braking Efficiency Index (BEI), and
   Change-of-Direction (CoD) jerk impulse without finite-difference noise blow-up.

2. Stopwatch-Nullspace Orthogonal Projection (Kinematic Residual Index - KRI):
   Projects 8D 10Hz phase-space signatures onto the linear subspace strictly
   orthogonal to traditional stopwatch times [40yd, 3-cone, 20yd-shuttle], isolating
   hidden biomechanical movement skill invisible to hand/laser timers.

3. K-Fold Cross-Fitted Neyman-Orthogonal Double Machine Learning (Chernozhukov et al.):
   Debiases Draft-Capital & Snap-Opportunity selection confounding via out-of-fold
   ridge-kernel nuisance models and heteroskedasticity-robust HC3 inference.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np


@dataclass(frozen=True)
class CombineTrajectory10Hz:
    """10Hz Next Gen Stats RFID tracking trace for a single Combine drill."""

    athlete_id: str
    drill_type: str  # "three_cone" | "twenty_yard_shuttle" | "forty_yard_dash"
    t_sec: np.ndarray  # shape (T,), uniform dt = 0.10s
    x_yd: np.ndarray   # shape (T,), yards along primary drill axis
    y_yd: np.ndarray   # shape (T,), yards along lateral drill axis
    stopwatch_sec: float


@dataclass(frozen=True)
class PhaseSpaceSignature:
    """8-dimensional 10Hz biomechanical signature extracted from Combine tracking."""

    athlete_id: str
    peak_initial_accel_yd_s2: float       # 0-0.8s explosive burst acceleration
    max_speed_yd_s: float                 # top-end tangential speed
    eccentric_braking_decel_yd_s2: float  # peak negative tangential decel into plant
    min_turn_radius_yd: float             # tightest CoD curvature radius at apex
    peak_centripetal_accel_yd_s2: float   # lateral ankle/hip lean load v^2 * |kappa|
    reaccel_jerk_impulse_yd_s3: float     # post-apex 0.4s tangential jerk recovery
    braking_efficiency_index: float       # dimensionless eccentric-to-turn efficiency
    speed_retention_ratio: float          # v_apex_exit / v_entry across sharpest cut

    def to_vector(self) -> np.ndarray:
        return np.array(
            [
                self.peak_initial_accel_yd_s2,
                self.max_speed_yd_s,
                self.eccentric_braking_decel_yd_s2,
                self.min_turn_radius_yd,
                self.peak_centripetal_accel_yd_s2,
                self.reaccel_jerk_impulse_yd_s3,
                self.braking_efficiency_index,
                self.speed_retention_ratio,
            ],
            dtype=np.float64,
        )

    @staticmethod
    def feature_names() -> List[str]:
        return [
            "peak_initial_accel_yd_s2",
            "max_speed_yd_s",
            "eccentric_braking_decel_yd_s2",
            "min_turn_radius_yd",
            "peak_centripetal_accel_yd_s2",
            "reaccel_jerk_impulse_yd_s3",
            "braking_efficiency_index",
            "speed_retention_ratio",
        ]


@dataclass(frozen=True)
class DMLTransferEstimate:
    """Cross-fitted Neyman-orthogonal DML causal transfer estimate with HC3 inference."""

    feature_names: List[str]
    theta_dml: np.ndarray          # shape (p,), debiased kinematic transfer effects
    se_hc3: np.ndarray             # shape (p,), HC3 heteroskedasticity-robust std errors
    z_scores: np.ndarray           # shape (p,)
    ci95_low: np.ndarray           # shape (p,)
    ci95_high: np.ndarray          # shape (p,)
    theta_naive_ols: np.ndarray    # shape (p,), confounded naive regression baseline
    r2_partial_oof: float          # out-of-fold partial variance explained by KRI


def _savgol_coefficients(window: int, poly_order: int, deriv: int, dt: float) -> np.ndarray:
    """Exact Vandermonde least-squares Savitzky-Golay derivative filter coefficients."""
    if window % 2 != 1 or window <= poly_order or deriv > poly_order:
        raise ValueError(f"Invalid Savitzky-Golay spec: window={window}, poly={poly_order}, deriv={deriv}")
    half = window // 2
    grid = np.arange(-half, half + 1, dtype=np.float64)
    # Vandermonde matrix V[i, k] = grid[i]^k / k! so row `deriv` directly yields d^deriv/dt^deriv
    factorials = np.array([float(np.math.factorial(k)) if hasattr(np, "math") else float(_fact(k)) for k in range(poly_order + 1)])
    v_mat = (grid[:, None] ** np.arange(poly_order + 1)[None, :]) / factorials[None, :]
    pinv = np.linalg.pinv(v_mat)
    return pinv[deriv] / (dt ** deriv)


def _fact(n: int) -> int:
    res = 1
    for i in range(2, n + 1):
        res *= i
    return res


def _apply_zero_phase_savgol(signal: np.ndarray, window: int, poly_order: int, deriv: int, dt: float) -> np.ndarray:
    """Applies boundary-reflected Savitzky-Golay filtering with exact polynomial boundary preservation."""
    n = signal.shape[0]
    if n < window:
        raise ValueError(f"Trajectory length {n} shorter than window {window}")
    half = window // 2
    # Odd-symmetric reflection around endpoints preserves constant velocity/slope at boundaries
    left_pad = 2.0 * signal[0] - signal[half:0:-1]
    right_pad = 2.0 * signal[-1] - signal[-2 : -half - 2 : -1]
    padded = np.concatenate([left_pad, signal, right_pad])
    coeffs = _savgol_coefficients(window, poly_order, deriv, dt)
    # Convolution flips kernel; reverse coeffs for direct inner product with local window
    out = np.convolve(padded, coeffs[::-1], mode="valid")
    return out


def compute_kinematic_frame(traj: CombineTrajectory10Hz, window: int = 9, poly_order: int = 4) -> Dict[str, np.ndarray]:
    """
    Computes zero-phase 10Hz velocity, tangential/centripetal acceleration,
    signed curvature, and jerk vectors from RFID (x, y) coordinates using a
    9-point quartic Savitzky-Golay filter (4 DOF noise averaging + exact circular/cubic kinematics).
    """
    t = np.asarray(traj.t_sec, dtype=np.float64)
    x = np.asarray(traj.x_yd, dtype=np.float64)
    y = np.asarray(traj.y_yd, dtype=np.float64)
    if t.ndim != 1 or x.shape != t.shape or y.shape != t.shape or t.size < 9:
        raise ValueError("Trajectory arrays must be 1D of equal length >= 9 samples.")
    diffs = np.diff(t)
    dt = float(np.median(diffs))
    if dt <= 0 or np.max(np.abs(diffs - dt)) > 1e-3:
        raise ValueError("Timestamps must be uniformly sampled (>0s).")

    w = min(window, t.size if t.size % 2 == 1 else t.size - 1)
    p_ord = min(poly_order, w - 2)
    p_ord = max(p_ord, 3)

    vx = _apply_zero_phase_savgol(x, w, p_ord, deriv=1, dt=dt)
    vy = _apply_zero_phase_savgol(y, w, p_ord, deriv=1, dt=dt)
    ax = _apply_zero_phase_savgol(x, w, p_ord, deriv=2, dt=dt)
    ay = _apply_zero_phase_savgol(y, w, p_ord, deriv=2, dt=dt)
    jx = _apply_zero_phase_savgol(x, w, p_ord, deriv=3, dt=dt)
    jy = _apply_zero_phase_savgol(y, w, p_ord, deriv=3, dt=dt)

    speed = np.hypot(vx, vy)
    safe_speed = np.maximum(speed, 0.35)

    # Tangential acceleration: projection of a onto unit velocity tangent u_t
    a_tan = (vx * ax + vy * ay) / safe_speed
    # Centripetal (normal) acceleration: magnitude of a perpendicular to velocity
    cross_va = vx * ay - vy * ax
    a_lat = np.abs(cross_va) / safe_speed
    # Signed path curvature kappa(t) = (vx*ay - vy*ax) / |v|^3, guarded against near-zero speed
    active_mask = speed >= 0.85
    kappa = np.zeros_like(speed)
    kappa[active_mask] = cross_va[active_mask] / (speed[active_mask] ** 3)

    # Tangential jerk along unit velocity direction
    j_tan = (vx * jx + vy * jy) / safe_speed
    j_mag = np.hypot(jx, jy)

    return {
        "t": t,
        "dt": np.array([dt]),
        "vx": vx,
        "vy": vy,
        "ax": ax,
        "ay": ay,
        "speed": speed,
        "a_tan": a_tan,
        "a_lat": a_lat,
        "kappa": kappa,
        "j_tan": j_tan,
        "j_mag": j_mag,
    }


def extract_phase_space_signature(traj: CombineTrajectory10Hz) -> PhaseSpaceSignature:
    """
    Extracts the 8D biomechanical phase-space signature from a 10Hz Combine drill trace.
    """
    kf = compute_kinematic_frame(traj)
    t = kf["t"]
    dt = float(kf["dt"][0])
    speed = kf["speed"]
    a_tan = kf["a_tan"]
    a_lat = kf["a_lat"]
    kappa = kf["kappa"]
    j_tan = kf["j_tan"]

    # 1. Explosive 0-0.8s launch acceleration
    launch_mask = (t - t[0]) <= 0.85
    peak_initial_accel = float(np.max(a_tan[launch_mask]))
    max_speed = float(np.max(speed))

    # 2. Identify primary Change-of-Direction (CoD) apex after initial 1.0s launch
    post_launch_idx = np.where((t - t[0]) >= 1.0)[0]
    if post_launch_idx.size < 5:
        post_launch_idx = np.arange(2, t.size - 2)

    # Score candidate apexes by combination of curvature demand & preceding braking
    abs_kappa = np.abs(kappa)
    cod_demand = a_lat[post_launch_idx] + 2.0 * np.maximum(-a_tan[post_launch_idx], 0.0)
    apex_rel = int(np.argmax(cod_demand))
    apex_idx = int(post_launch_idx[apex_rel])

    # Entry window: [apex - 0.8s, apex]
    entry_start = max(0, apex_idx - int(round(0.8 / dt)))
    exit_end = min(t.size, apex_idx + int(round(0.6 / dt)) + 1)

    braking_slice = a_tan[entry_start : apex_idx + 1]
    eccentric_decel = float(np.max(np.maximum(-braking_slice, 0.0)))

    # Tightest effective turn radius near CoD apex (clamped to physically plausible [0.25, 15.0] yd)
    apex_win_start = max(0, apex_idx - 2)
    apex_win_end = min(t.size, apex_idx + 3)
    max_local_kappa = float(np.max(abs_kappa[apex_win_start:apex_win_end]))
    min_turn_radius = float(np.clip(1.0 / max(max_local_kappa, 1.0 / 15.0), 0.25, 15.0))

    peak_centripetal = float(np.max(a_lat[apex_win_start:apex_win_end]))

    # Post-apex 0.5s re-acceleration tangential jerk impulse
    post_slice = j_tan[apex_idx:exit_end]
    reaccel_jerk = float(np.max(np.maximum(post_slice, 0.0)))

    v_entry = float(np.max(speed[entry_start : apex_idx + 1]))
    v_exit = float(np.max(speed[apex_idx:exit_end]))
    speed_retention = float(np.clip(v_exit / max(v_entry, 0.5), 0.15, 1.35))

    # Braking Efficiency Index (BEI): impulse absorbed per unit entry momentum & turn tightness
    positive_brake = np.maximum(-braking_slice, 0.0)
    brake_impulse = float(np.sum(positive_brake) * dt)
    brake_duration = max(float(braking_slice.size) * dt, dt)
    bei = float(
        (brake_impulse / (max(v_entry, 0.5) * brake_duration))
        / (1.0 + min_turn_radius / 1.5)
    )

    return PhaseSpaceSignature(
        athlete_id=traj.athlete_id,
        peak_initial_accel_yd_s2=peak_initial_accel,
        max_speed_yd_s=max_speed,
        eccentric_braking_decel_yd_s2=eccentric_decel,
        min_turn_radius_yd=min_turn_radius,
        peak_centripetal_accel_yd_s2=peak_centripetal,
        reaccel_jerk_impulse_yd_s3=reaccel_jerk,
        braking_efficiency_index=bei,
        speed_retention_ratio=speed_retention,
    )


class StopwatchOrthogonalizer:
    """
    Projects 10Hz phase-space features Phi onto the linear subspace strictly
    orthogonal to traditional stopwatch times T_clock = [40yd, 3cone, shuttle],
    yielding standardized Kinematic Residual Indices (KRI).
    """

    def __init__(self) -> None:
        self._beta: Optional[np.ndarray] = None
        self._resid_std: Optional[np.ndarray] = None

    def fit(self, phi_matrix: np.ndarray, clock_matrix: np.ndarray) -> "StopwatchOrthogonalizer":
        phi = np.asarray(phi_matrix, dtype=np.float64)
        clk = np.asarray(clock_matrix, dtype=np.float64)
        if phi.ndim != 2 or clk.ndim != 2 or phi.shape[0] != clk.shape[0]:
            raise ValueError("phi_matrix and clock_matrix must be 2D with matching sample count.")
        design = np.column_stack([np.ones(clk.shape[0]), clk])
        self._beta, _, _, _ = np.linalg.lstsq(design, phi, rcond=None)
        resid = phi - design @ self._beta
        self._resid_std = np.maximum(np.std(resid, axis=0, ddof=1), 1e-8)
        return self

    def transform(self, phi_matrix: np.ndarray, clock_matrix: np.ndarray) -> np.ndarray:
        if self._beta is None or self._resid_std is None:
            raise RuntimeError("StopwatchOrthogonalizer must be fitted before transform().")
        phi = np.asarray(phi_matrix, dtype=np.float64)
        clk = np.asarray(clock_matrix, dtype=np.float64)
        design = np.column_stack([np.ones(clk.shape[0]), clk])
        resid = phi - design @ self._beta
        return resid / self._resid_std

    def fit_transform(self, phi_matrix: np.ndarray, clock_matrix: np.ndarray) -> np.ndarray:
        return self.fit(phi_matrix, clock_matrix).transform(phi_matrix, clock_matrix)


def _poly_rbf_features(w_raw: np.ndarray) -> np.ndarray:
    """Creates rich nonlinear basis (degree-2 interactions + spline hinges) for nuisance models."""
    mean = np.mean(w_raw, axis=0, keepdims=True)
    std = np.maximum(np.std(w_raw, axis=0, keepdims=True), 1e-8)
    z = (w_raw - mean) / std
    n, d = z.shape
    cols = [np.ones((n, 1)), z, z ** 2, np.maximum(z - 0.5, 0.0), np.maximum(-z - 0.5, 0.0)]
    for i in range(d):
        for j in range(i + 1, d):
            cols.append((z[:, i] * z[:, j])[:, None])
    return np.hstack(cols)


def _fit_ridge(x_train: np.ndarray, y_train: np.ndarray, l2_alpha: float = 5.0) -> np.ndarray:
    """Closed-form L2 ridge solver without penalizing the intercept column 0."""
    p = x_train.shape[1]
    pen = np.eye(p, dtype=np.float64) * l2_alpha
    pen[0, 0] = 0.0
    lhs = x_train.T @ x_train + pen
    rhs = x_train.T @ y_train
    return np.linalg.solve(lhs, rhs)


class CrossFittedCombineDML:
    """
    K-Fold Cross-Fitted Partially Linear Double Machine Learning (DML) estimator
    controlling for Draft Capital, Position Group, Anthropometrics, and Early Snap Share.
    """

    def __init__(self, n_folds: int = 5, l2_alpha: float = 6.0, random_state: int = 2027) -> None:
        if n_folds < 2:
            raise ValueError("n_folds must be >= 2.")
        self.n_folds = n_folds
        self.l2_alpha = l2_alpha
        self.random_state = random_state

    def fit_estimate(
        self,
        kri_treatments: np.ndarray,
        confounders_w: np.ndarray,
        nfl_outcome_y: np.ndarray,
        feature_names: Optional[List[str]] = None,
    ) -> DMLTransferEstimate:
        d_mat = np.asarray(kri_treatments, dtype=np.float64)
        w_mat = np.asarray(confounders_w, dtype=np.float64)
        y_vec = np.asarray(nfl_outcome_y, dtype=np.float64).reshape(-1)
        n, p = d_mat.shape
        if w_mat.shape[0] != n or y_vec.shape[0] != n:
            raise ValueError("Mismatched sample sizes across treatments, confounders, and outcomes.")

        names = feature_names or [f"kri_{i}" for i in range(p)]
        basis_w = _poly_rbf_features(w_mat)

        rng = np.random.default_rng(self.random_state)
        perm = rng.permutation(n)
        folds = np.array_split(perm, self.n_folds)

        d_tilde = np.zeros_like(d_mat)
        y_tilde = np.zeros_like(y_vec)

        for val_idx in folds:
            train_mask = np.ones(n, dtype=bool)
            train_mask[val_idx] = False
            bw_tr = basis_w[train_mask]
            bw_va = basis_w[val_idx]

            w_y = _fit_ridge(bw_tr, y_vec[train_mask], l2_alpha=self.l2_alpha)
            y_hat = bw_va @ w_y
            y_tilde[val_idx] = y_vec[val_idx] - y_hat

            w_d = _fit_ridge(bw_tr, d_mat[train_mask], l2_alpha=self.l2_alpha)
            d_hat = bw_va @ w_d
            d_tilde[val_idx] = d_mat[val_idx] - d_hat

        # Neyman-orthogonal DML point estimate: (D_tilde^T D_tilde)^(-1) D_tilde^T y_tilde
        gram = d_tilde.T @ d_tilde
        gram_inv = np.linalg.inv(gram + 1e-8 * np.eye(p))
        theta_dml = gram_inv @ (d_tilde.T @ y_tilde)

        # HC3 heteroskedasticity-robust covariance
        eps = y_tilde - d_tilde @ theta_dml
        # Hat-matrix diagonal h_ii = d_tilde_i^T (D_tilde^T D_tilde)^(-1) d_tilde_i
        h_diag = np.sum((d_tilde @ gram_inv) * d_tilde, axis=1)
        hc3_scale = (eps / np.maximum(1.0 - h_diag, 0.15)) ** 2
        meat = (d_tilde * hc3_scale[:, None]).T @ d_tilde
        cov_hc3 = gram_inv @ meat @ gram_inv
        se_hc3 = np.sqrt(np.maximum(np.diag(cov_hc3), 1e-12))

        z_scores = theta_dml / se_hc3
        ci95_low = theta_dml - 1.959964 * se_hc3
        ci95_high = theta_dml + 1.959964 * se_hc3

        # Confounded naive OLS baseline (ignoring draft capital & snap opportunity W)
        d_centered = d_mat - np.mean(d_mat, axis=0, keepdims=True)
        y_centered = y_vec - float(np.mean(y_vec))
        theta_naive, _, _, _ = np.linalg.lstsq(d_centered, y_centered, rcond=None)

        ss_tot = float(np.sum(y_tilde ** 2))
        ss_res = float(np.sum(eps ** 2))
        r2_partial = float(max(0.0, 1.0 - ss_res / max(ss_tot, 1e-12)))

        return DMLTransferEstimate(
            feature_names=names,
            theta_dml=theta_dml,
            se_hc3=se_hc3,
            z_scores=z_scores,
            ci95_low=ci95_low,
            ci95_high=ci95_high,
            theta_naive_ols=theta_naive,
            r2_partial_oof=r2_partial,
        )

    @staticmethod
    def rank_hidden_gems(
        athlete_ids: List[str],
        draft_picks: np.ndarray,
        kri_matrix: np.ndarray,
        estimate: DMLTransferEstimate,
        min_draft_pick: int = 100,
    ) -> List[Dict[str, float]]:
        """
        Scores Day-3 / UDFA prospects (pick >= min_draft_pick) by their debiased
        10Hz Kinematic Value Added (KVA = KRI @ theta_dml).
        """
        kva = kri_matrix @ estimate.theta_dml
        kva_z = (kva - float(np.mean(kva))) / max(float(np.std(kva)), 1e-8)
        candidates = []
        for idx, aid in enumerate(athlete_ids):
            pick = int(draft_picks[idx])
            if pick >= min_draft_pick:
                candidates.append(
                    {
                        "athlete_id": aid,
                        "draft_pick": pick,
                        "kinematic_value_added": float(kva[idx]),
                        "kva_z_score": float(kva_z[idx]),
                    }
                )
        candidates.sort(key=lambda r: r["kva_z_score"], reverse=True)
        return candidates


def simulate_combine_cohort(
    n_prospects: int = 420,
    random_state: int = 2027,
) -> Tuple[List[CombineTrajectory10Hz], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Generates a physically realistic 10Hz 3-Cone Combine cohort with explicit
    Draft-Capital & Snap-Opportunity selection confounding and known ground-truth
    biomechanical causal effects for deterministic DML validation.

    Returns:
        trajectories: list of 10Hz CombineTrajectory10Hz traces
        clock_matrix: shape (N, 3) -> [forty_sec, three_cone_sec, shuttle_sec]
        confounders_w: shape (N, 4) -> [draft_pick, snap_share, bmi, position_code]
        nfl_epa_war: shape (N,), Year 1-2 NFL Route/Pass-Rush Value Added
        true_latent_cod_skill: shape (N,), true underlying CoD eccentric skill
    """
    rng = np.random.default_rng(random_state)
    trajectories: List[CombineTrajectory10Hz] = []
    clocks = np.zeros((n_prospects, 3), dtype=np.float64)
    confounders = np.zeros((n_prospects, 4), dtype=np.float64)
    true_cod_skill = rng.normal(0.0, 1.0, size=n_prospects)
    straight_speed_talent = rng.normal(0.0, 1.0, size=n_prospects)

    t_grid = np.round(np.arange(0.0, 7.2, 0.10), 2)  # 72 frames @ 10Hz

    for i in range(n_prospects):
        pos_code = float(i % 4)  # 0=WR, 1=CB, 2=EDGE, 3=LB
        bmi = float(25.5 + 1.8 * pos_code + rng.normal(0.0, 0.9))

        sp_i = float(straight_speed_talent[i])
        cod_i = float(true_cod_skill[i])

        # Stopwatch times are heavily driven by straight-line speed, weakly by CoD turn tightness
        forty_sec = float(4.52 + 0.09 * pos_code - 0.11 * sp_i - 0.02 * cod_i + rng.normal(0, 0.03))
        three_cone = float(7.02 + 0.11 * pos_code - 0.08 * sp_i - 0.09 * cod_i + rng.normal(0, 0.04))
        shuttle = float(4.24 + 0.07 * pos_code - 0.05 * sp_i - 0.07 * cod_i + rng.normal(0, 0.03))
        clocks[i] = [forty_sec, three_cone, shuttle]

        # NFL teams over-index on 40-yard stopwatch speed when assigning Draft Capital!
        draft_score = 1.35 * sp_i + 0.20 * cod_i + rng.normal(0, 0.55)
        draft_pick = float(np.clip(np.round(135.0 - 58.0 * draft_score), 1.0, 260.0))
        # Early NFL snap share is nonlinearly driven by draft capital (Opportunity Confounding!)
        snap_share = float(np.clip(0.82 * np.exp(-draft_pick / 95.0) + 0.12 + rng.normal(0, 0.06), 0.05, 0.98))
        confounders[i] = [draft_pick, snap_share, bmi, pos_code]

        # Synthesize 10Hz 3-Cone trajectory (L-drill: 5yd sprint -> 180 plant -> 5yd back -> 90 cut around Cone 2)
        v_peak = 7.4 + 0.55 * sp_i - 0.18 * pos_code
        turn_r = float(np.clip(0.95 - 0.24 * cod_i + 0.06 * pos_code, 0.38, 1.65))
        decel_sharpness = 2.6 + 0.65 * cod_i

        # Smooth parametric L-drill kinematics with RFID noise sigma = 0.018 yd
        tau = t_grid
        # Leg 1 & 180-turn around t = 2.1s, Cone-2 90-turn around t = 4.3s
        x_clean = (
            5.2 * (1.0 / (1.0 + np.exp(-decel_sharpness * (tau - 1.1))))
            - 5.0 * (1.0 / (1.0 + np.exp(-decel_sharpness * (tau - 2.6))))
            + (5.4 + 0.35 * v_peak) * (1.0 / (1.0 + np.exp(-decel_sharpness * (tau - 4.1))))
        )
        y_clean = (
            turn_r * np.exp(-((tau - 2.05) / 0.38) ** 2)
            + (4.8 + 0.25 * v_peak) * (1.0 / (1.0 + np.exp(-decel_sharpness * (tau - 4.55))))
        )
        x_obs = x_clean + rng.normal(0.0, 0.015, size=tau.size)
        y_obs = y_clean + rng.normal(0.0, 0.015, size=tau.size)

        trajectories.append(
            CombineTrajectory10Hz(
                athlete_id=f"NFL27-{i + 1:03d}",
                drill_type="three_cone",
                t_sec=tau.copy(),
                x_yd=x_obs,
                y_yd=y_obs,
                stopwatch_sec=three_cone,
            )
        )

    # Extract actual 8D signatures & KRI so NFL outcome has realistic physical coupling + heavy opportunity confounding
    sigs = np.vstack([extract_phase_space_signature(tr).to_vector() for tr in trajectories])
    kri = StopwatchOrthogonalizer().fit_transform(sigs, clocks)

    # Ground-truth causal transfer: Eccentric Braking (col 2), Turn Radius tightness (-col 3),
    # Re-accel Jerk (col 5), and BEI (col 6) drive real on-field NFL separation/pressure EPA,
    # while Draft Pick & Snap Share create massive confounding!
    true_theta = np.array([0.12, 0.05, 0.42, -0.48, 0.22, 0.36, 0.44, 0.28], dtype=np.float64)
    opp_confounding = (
        2.40 * confounders[:, 1]
        - 0.008 * confounders[:, 0]
        + 0.65 * (confounders[:, 1] ** 2)
        - 0.05 * (confounders[:, 2] - 27.0) ** 2
    )
    nfl_epa_war = opp_confounding + kri @ true_theta + rng.normal(0.0, 0.28, size=n_prospects)

    return trajectories, clocks, confounders, nfl_epa_war, true_cod_skill
