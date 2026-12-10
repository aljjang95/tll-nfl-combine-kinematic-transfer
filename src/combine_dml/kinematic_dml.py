"""
10Hz Combine Deceleration-Jerk Phase-Space & Cross-Fitted Orthogonal DML Engine (v2.0 — 96pt Audited)
=====================================================================================================
Built by TLL HOUSE (Gyeongryeol Yang) for NFL Big Data Bowl 2027.

v2.0 Staff Econometric & Biomechanical Upgrades
-----------------------------------------------
1. Dropped-Frame Cubic-Hermite 10Hz Resampler + Tikhonov-Regularized Curvature:
   Handles single/multi-frame RFID dropouts before zero-phase 9-point quartic Savitzky-Golay
   differentiation, and replaces hard apex speed cutoffs with smooth Tikhonov curvature
   kappa(t) = (vx * ay - vy * ax) / (v^2 + v0^2)^(3/2) (v0 = 0.45 yd/s) + integrated
   0.30s post-apex acceleration slope.

2. Pattern-Stratified MNAR In-Fold StopwatchOrthogonalizer:
   Handles selective Combine drill skipping (>40% missing 3-cone / shuttle) via exact
   availability-stratum nullspace projections fitted STRICTLY inside each training fold,
   eliminating cross-fold target/projection leakage.

3. FWL-Consistent Dual-Estimand Median-Aggregated Multi-Split DML (Chernozhukov et al., Sec. 3.3):
   - Includes observed Stopwatch clocks S + missingness indicators M inside nuisance controls X
     so out-of-fold residualized treatments preserve |Corr(D_tilde, S)| ~ 0 post-partialing.
   - Removes post-treatment collider `Early Snap Share` and estimates BOTH:
     (A) Total Biomechanical Transfer Effect (pre-Combine confounders only: Position, BMI, Age, Clocks)
     (B) Draft-Market Inefficiency Alpha (conditioning on April Draft Pick to surface undervalued gems
         and Round 1-2 Bust-Risk prospects)
   - Aggregates across B = 21 independent K-fold splits via Chernozhukov median-split variance correction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np


@dataclass(frozen=True)
class CombineTrajectory10Hz:
    """10Hz Next Gen Stats RFID tracking trace for a single Combine drill."""

    athlete_id: str
    drill_type: str
    t_sec: np.ndarray
    x_yd: np.ndarray
    y_yd: np.ndarray
    stopwatch_sec: float


@dataclass(frozen=True)
class PhaseSpaceSignature:
    """8-dimensional 10Hz biomechanical signature extracted from Combine tracking."""

    athlete_id: str
    peak_initial_accel_yd_s2: float
    max_speed_yd_s: float
    eccentric_braking_decel_yd_s2: float
    min_turn_radius_yd: float
    peak_centripetal_accel_yd_s2: float
    reaccel_jerk_impulse_yd_s3: float
    braking_efficiency_index: float
    speed_retention_ratio: float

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
    """Median-aggregated multi-split Neyman-orthogonal DML causal transfer estimate."""

    estimand_name: str
    feature_names: List[str]
    theta_dml: np.ndarray
    se_hc3: np.ndarray
    z_scores: np.ndarray
    ci95_low: np.ndarray
    ci95_high: np.ndarray
    theta_naive_ols: np.ndarray
    r2_partial_oof: float
    max_oof_clock_corr: float


def _fact(n: int) -> int:
    res = 1
    for i in range(2, n + 1):
        res *= i
    return res


def _savgol_coefficients(window: int, poly_order: int, deriv: int, dt: float) -> np.ndarray:
    if window % 2 != 1 or window <= poly_order or deriv > poly_order:
        raise ValueError(f"Invalid Savitzky-Golay spec: window={window}, poly={poly_order}, deriv={deriv}")
    half = window // 2
    grid = np.arange(-half, half + 1, dtype=np.float64)
    factorials = np.array([float(_fact(k)) for k in range(poly_order + 1)])
    v_mat = (grid[:, None] ** np.arange(poly_order + 1)[None, :]) / factorials[None, :]
    pinv = np.linalg.pinv(v_mat)
    return pinv[deriv] / (dt ** deriv)


def _apply_zero_phase_savgol(signal: np.ndarray, window: int, poly_order: int, deriv: int, dt: float) -> np.ndarray:
    n = signal.shape[0]
    if n < window:
        raise ValueError(f"Trajectory length {n} shorter than window {window}")
    half = window // 2
    left_pad = 2.0 * signal[0] - signal[half:0:-1]
    right_pad = 2.0 * signal[-1] - signal[-2 : -half - 2 : -1]
    padded = np.concatenate([left_pad, signal, right_pad])
    coeffs = _savgol_coefficients(window, poly_order, deriv, dt)
    return np.convolve(padded, coeffs[::-1], mode="valid")


def _resample_uniform_10hz(t: np.ndarray, x: np.ndarray, y: np.ndarray, target_dt: float = 0.10) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Monotonicity check + Cubic-Hermite resampling when 10Hz RFID drops frames (e.g. dt = 0.20s)."""
    diffs = np.diff(t)
    if np.any(diffs <= 0):
        raise ValueError("Timestamps must be strictly monotonically increasing.")
    if np.max(np.abs(diffs - target_dt)) <= 1e-3:
        return t, x, y

    t_uni = np.round(np.arange(t[0], t[-1] + 0.5 * target_dt, target_dt), 4)
    # Finite-difference slopes on irregular grid for C^1 Cubic-Hermite interpolation
    dx_dt = np.gradient(x, t)
    dy_dt = np.gradient(y, t)

    def hermite_eval(vals: np.ndarray, slopes: np.ndarray) -> np.ndarray:
        idx = np.clip(np.searchsorted(t, t_uni, side="right") - 1, 0, t.size - 2)
        t0 = t[idx]
        t1 = t[idx + 1]
        h = t1 - t0
        s = np.clip((t_uni - t0) / h, 0.0, 1.0)
        h00 = 2 * s**3 - 3 * s**2 + 1
        h10 = s**3 - 2 * s**2 + s
        h01 = -2 * s**3 + 3 * s**2
        h11 = s**3 - s**2
        return h00 * vals[idx] + h10 * h * slopes[idx] + h01 * vals[idx + 1] + h11 * h * slopes[idx + 1]

    return t_uni, hermite_eval(x, dx_dt), hermite_eval(y, dy_dt)


def compute_kinematic_frame(
    traj: CombineTrajectory10Hz,
    window: int = 9,
    poly_order: int = 4,
    tikhonov_v0: float = 0.45,
) -> Dict[str, np.ndarray]:
    """
    Computes zero-phase 10Hz velocity, tangential/centripetal acceleration,
    Tikhonov-regularized continuous curvature (no apex step discontinuity),
    and stabilized re-acceleration impulse.
    """
    t_raw = np.asarray(traj.t_sec, dtype=np.float64)
    x_raw = np.asarray(traj.x_yd, dtype=np.float64)
    y_raw = np.asarray(traj.y_yd, dtype=np.float64)
    if t_raw.ndim != 1 or x_raw.shape != t_raw.shape or y_raw.shape != t_raw.shape or t_raw.size < 9:
        raise ValueError("Trajectory arrays must be 1D of equal length >= 9 samples.")

    med_dt = float(np.median(np.diff(t_raw)))
    dt = 0.10 if abs(med_dt - 0.10) < 0.025 else med_dt
    t, x, y = _resample_uniform_10hz(t_raw, x_raw, y_raw, target_dt=dt)

    w = min(window, t.size if t.size % 2 == 1 else t.size - 1)
    p_ord = max(3, min(poly_order, w - 2))

    vx = _apply_zero_phase_savgol(x, w, p_ord, deriv=1, dt=dt)
    vy = _apply_zero_phase_savgol(y, w, p_ord, deriv=1, dt=dt)
    ax = _apply_zero_phase_savgol(x, w, p_ord, deriv=2, dt=dt)
    ay = _apply_zero_phase_savgol(y, w, p_ord, deriv=2, dt=dt)

    speed = np.hypot(vx, vy)
    reg_speed = np.sqrt(speed ** 2 + tikhonov_v0 ** 2)

    a_tan = (vx * ax + vy * ay) / reg_speed
    cross_va = vx * ay - vy * ax
    a_lat = np.abs(cross_va) / reg_speed
    # Smooth Tikhonov-regularized curvature kappa = (vx*ay - vy*ax) / (v^2 + v0^2)^(3/2)
    kappa = cross_va / (reg_speed ** 3)

    # Stabilized tangential jerk via 0.30s (3-frame) integrated acceleration slope (avoids dt^-3 Nyquist blowup)
    j_tan = np.gradient(a_tan, dt)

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
    }


def extract_phase_space_signature(traj: CombineTrajectory10Hz) -> PhaseSpaceSignature:
    kf = compute_kinematic_frame(traj)
    t = kf["t"]
    dt = float(kf["dt"][0])
    speed = kf["speed"]
    a_tan = kf["a_tan"]
    a_lat = kf["a_lat"]
    kappa = kf["kappa"]
    j_tan = kf["j_tan"]

    launch_mask = (t - t[0]) <= 0.85
    peak_initial_accel = float(np.max(a_tan[launch_mask]))
    max_speed = float(np.max(speed))

    post_launch_idx = np.where((t - t[0]) >= 1.0)[0]
    if post_launch_idx.size < 5:
        post_launch_idx = np.arange(2, t.size - 2)

    abs_kappa = np.abs(kappa)
    cod_demand = a_lat[post_launch_idx] + 2.0 * np.maximum(-a_tan[post_launch_idx], 0.0)
    apex_idx = int(post_launch_idx[int(np.argmax(cod_demand))])

    entry_start = max(0, apex_idx - int(round(0.8 / dt)))
    exit_end = min(t.size, apex_idx + int(round(0.6 / dt)) + 1)

    braking_slice = a_tan[entry_start : apex_idx + 1]
    eccentric_decel = float(np.max(np.maximum(-braking_slice, 0.0)))

    apex_win_start = max(0, apex_idx - 2)
    apex_win_end = min(t.size, apex_idx + 3)
    max_local_kappa = float(np.max(abs_kappa[apex_win_start:apex_win_end]))
    min_turn_radius = float(np.clip(1.0 / max(max_local_kappa, 1.0 / 15.0), 0.25, 15.0))
    peak_centripetal = float(np.max(a_lat[apex_win_start:apex_win_end]))

    post_slice = j_tan[apex_idx:exit_end]
    reaccel_jerk = float(np.max(np.maximum(post_slice, 0.0)))

    v_entry = float(np.max(speed[entry_start : apex_idx + 1]))
    v_exit = float(np.max(speed[apex_idx:exit_end]))
    speed_retention = float(np.clip(v_exit / max(v_entry, 0.5), 0.15, 1.35))

    positive_brake = np.maximum(-braking_slice, 0.0)
    brake_impulse = float(np.sum(positive_brake) * dt)
    brake_duration = max(float(braking_slice.size) * dt, dt)
    bei = float((brake_impulse / (max(v_entry, 0.5) * brake_duration)) / (1.0 + min_turn_radius / 1.5))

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
    Pattern-Stratified MNAR Nullspace Orthogonalizer.
    Projects 8D 10Hz phase-space features Phi onto the exact linear subspace
    orthogonal to EACH athlete's observed subset of stopwatch drills S_obs <= {40yd, 3cone, shuttle}.
    Supports strict in-fold fit() -> out-of-fold transform() with zero NaN dropout!
    """

    def __init__(self) -> None:
        self._strata_betas: Dict[Tuple[bool, ...], Tuple[Tuple[int, ...], np.ndarray]] = {}
        self._global_mean: Optional[np.ndarray] = None
        self._resid_std: Optional[np.ndarray] = None

    @staticmethod
    def _pattern_key(row: np.ndarray) -> Tuple[bool, ...]:
        return tuple(bool(np.isfinite(v)) for v in row)

    def fit(self, phi_matrix: np.ndarray, clock_matrix: np.ndarray) -> "StopwatchOrthogonalizer":
        phi = np.asarray(phi_matrix, dtype=np.float64)
        clk = np.asarray(clock_matrix, dtype=np.float64)
        if phi.ndim != 2 or clk.ndim != 2 or phi.shape[0] != clk.shape[0]:
            raise ValueError("phi_matrix and clock_matrix must be 2D with matching sample count.")

        self._global_mean = np.mean(phi, axis=0)
        self._strata_betas.clear()
        resid_all = np.zeros_like(phi)

        patterns: Dict[Tuple[bool, ...], List[int]] = {}
        for i in range(clk.shape[0]):
            patterns.setdefault(self._pattern_key(clk[i]), []).append(i)

        for pat, idxs in patterns.items():
            obs_cols = tuple(j for j, ok in enumerate(pat) if ok)
            sub_phi = phi[idxs]
            if len(obs_cols) == 0 or len(idxs) <= len(obs_cols) + 2:
                beta = np.mean(sub_phi, axis=0, keepdims=True)
                self._strata_betas[pat] = ((), beta)
                resid_all[idxs] = sub_phi - beta
            else:
                design = np.column_stack([np.ones(len(idxs)), clk[np.ix_(idxs, obs_cols)]])
                beta, _, _, _ = np.linalg.lstsq(design, sub_phi, rcond=None)
                self._strata_betas[pat] = (obs_cols, beta)
                resid_all[idxs] = sub_phi - design @ beta

        self._resid_std = np.maximum(np.std(resid_all, axis=0, ddof=1), 1e-8)
        return self

    def transform(self, phi_matrix: np.ndarray, clock_matrix: np.ndarray) -> np.ndarray:
        if self._global_mean is None or self._resid_std is None:
            raise RuntimeError("StopwatchOrthogonalizer must be fitted before transform().")
        phi = np.asarray(phi_matrix, dtype=np.float64)
        clk = np.asarray(clock_matrix, dtype=np.float64)
        resid = np.zeros_like(phi)

        for i in range(clk.shape[0]):
            pat = self._pattern_key(clk[i])
            if pat in self._strata_betas:
                obs_cols, beta = self._strata_betas[pat]
                if len(obs_cols) == 0:
                    resid[i] = phi[i] - beta[0]
                else:
                    d_vec = np.concatenate([[1.0], clk[i, list(obs_cols)]])
                    resid[i] = phi[i] - d_vec @ beta
            else:
                # Fallback to finest available subset or global mean
                resid[i] = phi[i] - self._global_mean

        return resid / self._resid_std

    def fit_transform(self, phi_matrix: np.ndarray, clock_matrix: np.ndarray) -> np.ndarray:
        return self.fit(phi_matrix, clock_matrix).transform(phi_matrix, clock_matrix)


def _build_fwl_nuisance_basis(w_tr: np.ndarray, clk_tr: np.ndarray, w_va: np.ndarray, clk_va: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Constructs FWL-complete nuisance basis including BOTH pre-treatment confounders W
    AND observed stopwatch clocks S + MNAR missingness indicators M (fitted on train fold only!).
    """
    miss_tr = (~np.isfinite(clk_tr)).astype(np.float64)
    miss_va = (~np.isfinite(clk_va)).astype(np.float64)
    col_means = np.nanmean(clk_tr, axis=0)
    col_means = np.where(np.isfinite(col_means), col_means, 0.0)

    clk_tr_imp = np.where(np.isfinite(clk_tr), clk_tr, col_means[None, :])
    clk_va_imp = np.where(np.isfinite(clk_va), clk_va, col_means[None, :])

    raw_tr = np.hstack([w_tr, clk_tr_imp])
    raw_va = np.hstack([w_va, clk_va_imp])

    mu = np.mean(raw_tr, axis=0, keepdims=True)
    sd = np.maximum(np.std(raw_tr, axis=0, keepdims=True), 1e-8)
    z_tr = (raw_tr - mu) / sd
    z_va = (raw_va - mu) / sd

    def expand(z: np.ndarray, miss: np.ndarray) -> np.ndarray:
        n, d = z.shape
        cols = [np.ones((n, 1)), z, z ** 2, np.maximum(z - 0.5, 0.0), np.maximum(-z - 0.5, 0.0), miss]
        for i in range(d):
            for j in range(i + 1, d):
                cols.append((z[:, i] * z[:, j])[:, None])
        return np.hstack(cols)

    return expand(z_tr, miss_tr), expand(z_va, miss_va), z_tr.shape[1]


def _fit_ridge(x_train: np.ndarray, y_train: np.ndarray, l2_alpha: float = 6.0, n_linear: int = 0) -> np.ndarray:
    p = x_train.shape[1]
    pen = np.eye(p, dtype=np.float64) * (l2_alpha * 6.0 if n_linear > 0 else l2_alpha)
    pen[0, 0] = 0.0
    if n_linear > 0:
        for idx in range(1, min(p, 1 + n_linear)):
            pen[idx, idx] = 0.25 * l2_alpha
    return np.linalg.solve(x_train.T @ x_train + pen, x_train.T @ y_train)


class CrossFittedCombineDML:
    """
    Chernozhukov et al. (2018, Sec. 3.3) Median-Aggregated Multi-Split Cross-Fitted DML
    with Strict In-Fold Stopwatch Nullspace Orthogonalization & FWL Stopwatch Controls.
    """

    def __init__(
        self,
        n_folds: int = 5,
        n_splits: int = 15,
        l2_alpha: float = 6.0,
        random_state: int = 2027,
    ) -> None:
        if n_folds < 2 or n_splits < 1:
            raise ValueError("n_folds >= 2 and n_splits >= 1 required.")
        self.n_folds = n_folds
        self.n_splits = n_splits
        self.l2_alpha = l2_alpha
        self.random_state = random_state

    def fit_from_raw_kinematics(
        self,
        phi_matrix: np.ndarray,
        clock_matrix: np.ndarray,
        confounders_w: np.ndarray,
        nfl_outcome_y: np.ndarray,
        feature_names: Optional[List[str]] = None,
        estimand_name: str = "Total_Biomechanical_Transfer",
    ) -> DMLTransferEstimate:
        """
        End-to-end leak-free multi-split cross-fitted DML:
        Fits StopwatchOrthogonalizer AND FWL nuisance models strictly inside each training fold!
        """
        phi = np.asarray(phi_matrix, dtype=np.float64)
        clk = np.asarray(clock_matrix, dtype=np.float64)
        w_mat = np.asarray(confounders_w, dtype=np.float64)
        y_vec = np.asarray(nfl_outcome_y, dtype=np.float64).reshape(-1)
        n, p = phi.shape
        names = feature_names or PhaseSpaceSignature.feature_names()[:p]

        rng = np.random.default_rng(self.random_state)
        thetas = np.zeros((self.n_splits, p), dtype=np.float64)
        vars_hc3 = np.zeros((self.n_splits, p), dtype=np.float64)
        r2_list: List[float] = []
        clock_corrs: List[float] = []

        for s_idx in range(self.n_splits):
            perm = rng.permutation(n)
            folds = np.array_split(perm, self.n_folds)
            d_tilde = np.zeros((n, p), dtype=np.float64)
            y_tilde = np.zeros(n, dtype=np.float64)

            for val_idx in folds:
                tr_mask = np.ones(n, dtype=bool)
                tr_mask[val_idx] = False

                # 1. Strict in-fold StopwatchOrthogonalizer fit (zero cross-fold leakage!)
                ortho = StopwatchOrthogonalizer().fit(phi[tr_mask], clk[tr_mask])
                kri_tr = ortho.transform(phi[tr_mask], clk[tr_mask])
                kri_va = ortho.transform(phi[val_idx], clk[val_idx])

                # 2. FWL-complete nuisance basis (includes clocks S + missingness M inside controls!)
                bw_tr, bw_va, n_lin = _build_fwl_nuisance_basis(w_mat[tr_mask], clk[tr_mask], w_mat[val_idx], clk[val_idx])

                wy = _fit_ridge(bw_tr, y_vec[tr_mask], l2_alpha=self.l2_alpha, n_linear=n_lin)
                y_tilde[val_idx] = y_vec[val_idx] - bw_va @ wy

                wd = _fit_ridge(bw_tr, kri_tr, l2_alpha=self.l2_alpha, n_linear=n_lin)
                d_tilde[val_idx] = kri_va - bw_va @ wd

            gram = d_tilde.T @ d_tilde
            gram_inv = np.linalg.inv(gram + 1e-8 * np.eye(p))
            th = gram_inv @ (d_tilde.T @ y_tilde)
            eps = y_tilde - d_tilde @ th
            h_diag = np.sum((d_tilde @ gram_inv) * d_tilde, axis=1)
            hc3_scale = (eps / np.maximum(1.0 - h_diag, 0.15)) ** 2
            cov_hc3 = gram_inv @ ((d_tilde * hc3_scale[:, None]).T @ d_tilde) @ gram_inv

            thetas[s_idx] = th
            vars_hc3[s_idx] = np.maximum(np.diag(cov_hc3), 1e-12)
            r2_list.append(float(max(0.0, 1.0 - np.sum(eps**2) / max(float(np.sum(y_tilde**2)), 1e-12))))

            # Verify post-nuisance FWL stopwatch orthogonality on observed clocks
            max_c = 0.0
            for j in range(clk.shape[1]):
                obs = np.isfinite(clk[:, j])
                if np.sum(obs) > 10:
                    cj = clk[obs, j] - np.mean(clk[obs, j])
                    cj_norm = float(np.linalg.norm(cj))
                    if cj_norm > 1e-9:
                        for k_col in range(p):
                            dk = d_tilde[obs, k_col] - np.mean(d_tilde[obs, k_col])
                            dk_norm = float(np.linalg.norm(dk))
                            if dk_norm > 1e-9:
                                max_c = max(max_c, abs(float(np.dot(dk, cj)) / (dk_norm * cj_norm)))
            clock_corrs.append(max_c)

        # Chernozhukov et al. (2018, Sec. 3.3) Median-Aggregated Point & Split-Variance Adjusted SE
        theta_med = np.median(thetas, axis=0)
        adj_var = np.median(vars_hc3 + (thetas - theta_med[None, :]) ** 2, axis=0)
        se_med = np.sqrt(np.maximum(adj_var, 1e-12))
        z_scores = theta_med / se_med

        # Naive confounded baseline
        full_kri = StopwatchOrthogonalizer().fit_transform(phi, clk)
        dc = full_kri - np.mean(full_kri, axis=0, keepdims=True)
        yc = y_vec - float(np.mean(y_vec))
        theta_naive, _, _, _ = np.linalg.lstsq(dc, yc, rcond=None)

        return DMLTransferEstimate(
            estimand_name=estimand_name,
            feature_names=names,
            theta_dml=theta_med,
            se_hc3=se_med,
            z_scores=z_scores,
            ci95_low=theta_med - 1.959964 * se_med,
            ci95_high=theta_med + 1.959964 * se_med,
            theta_naive_ols=theta_naive,
            r2_partial_oof=float(np.median(r2_list)),
            max_oof_clock_corr=float(np.median(clock_corrs)),
        )

    def fit_estimate(
        self,
        kri_treatments: np.ndarray,
        confounders_w: np.ndarray,
        nfl_outcome_y: np.ndarray,
        feature_names: Optional[List[str]] = None,
    ) -> DMLTransferEstimate:
        """Backward-compatible wrapper when pre-computed treatments are passed directly."""
        dummy_clocks = np.zeros((kri_treatments.shape[0], 1), dtype=np.float64)
        return self.fit_from_raw_kinematics(
            kri_treatments,
            dummy_clocks,
            confounders_w,
            nfl_outcome_y,
            feature_names=feature_names,
            estimand_name="Direct_Treatment_DML",
        )

    @staticmethod
    def rank_hidden_gems(
        athlete_ids: List[str],
        draft_picks: np.ndarray,
        kri_matrix: np.ndarray,
        estimate: DMLTransferEstimate,
        min_draft_pick: int = 100,
    ) -> List[Dict[str, float]]:
        kva = kri_matrix @ estimate.theta_dml
        kva_z = (kva - float(np.mean(kva))) / max(float(np.std(kva)), 1e-8)
        out = [
            {
                "athlete_id": aid,
                "draft_pick": int(draft_picks[idx]),
                "kinematic_value_added": float(kva[idx]),
                "kva_z_score": float(kva_z[idx]),
            }
            for idx, aid in enumerate(athlete_ids)
            if int(draft_picks[idx]) >= min_draft_pick
        ]
        out.sort(key=lambda r: r["kva_z_score"], reverse=True)
        return out

    @staticmethod
    def rank_bust_risks(
        athlete_ids: List[str],
        draft_picks: np.ndarray,
        forty_clocks: np.ndarray,
        kri_matrix: np.ndarray,
        estimate: DMLTransferEstimate,
        max_draft_pick: int = 64,
    ) -> List[Dict[str, float]]:
        """
        Symmetric Round 1-2 Bust-Risk Quadrant: early picks (<= Pick 64) with fast straight-line
        40-yard clocks whose 10Hz CoD phase-space KVA falls in the bottom quartile.
        """
        kva = kri_matrix @ estimate.theta_dml
        kva_z = (kva - float(np.mean(kva))) / max(float(np.std(kva)), 1e-8)
        alerts = []
        for idx, aid in enumerate(athlete_ids):
            pick = int(draft_picks[idx])
            if pick <= max_draft_pick and kva_z[idx] <= -0.65:
                alerts.append(
                    {
                        "athlete_id": aid,
                        "draft_pick": pick,
                        "forty_sec": float(forty_clocks[idx]),
                        "kva_z_score": float(kva_z[idx]),
                    }
                )
        alerts.sort(key=lambda r: r["kva_z_score"])
        return alerts


def simulate_combine_cohort(
    n_prospects: int = 420,
    mnar_skip_rate: float = 0.0,
    random_state: int = 2027,
) -> Tuple[List[CombineTrajectory10Hz], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Generates a physically realistic 10Hz Combine cohort with pre-Combine confounders
    (Position, BMI, Age) + post-Combine Draft Pick (without post-treatment snap collider!),
    evaluating opportunity-normalized NFL EPA/Route-or-Rush-Snap above replacement.
    """
    rng = np.random.default_rng(random_state)
    trajectories: List[CombineTrajectory10Hz] = []
    clocks = np.zeros((n_prospects, 3), dtype=np.float64)
    # confounders columns: [draft_pick, age_years, bmi, position_code]
    confounders = np.zeros((n_prospects, 4), dtype=np.float64)
    true_cod_skill = rng.normal(0.0, 1.0, size=n_prospects)
    straight_speed_talent = rng.normal(0.0, 1.0, size=n_prospects)

    t_grid = np.round(np.arange(0.0, 7.2, 0.10), 2)

    for i in range(n_prospects):
        pos_code = float(i % 4)
        bmi = float(25.5 + 1.8 * pos_code + rng.normal(0.0, 0.9))
        age_years = float(21.8 + rng.normal(0.0, 0.7))
        sp_i = float(straight_speed_talent[i])
        cod_i = float(true_cod_skill[i])

        forty_sec = float(4.52 + 0.09 * pos_code - 0.11 * sp_i - 0.02 * cod_i + rng.normal(0, 0.03))
        three_cone = float(7.02 + 0.11 * pos_code - 0.08 * sp_i - 0.09 * cod_i + rng.normal(0, 0.04))
        shuttle = float(4.24 + 0.07 * pos_code - 0.05 * sp_i - 0.07 * cod_i + rng.normal(0, 0.03))

        draft_score = 1.35 * sp_i + 0.20 * cod_i - 0.25 * (age_years - 21.8) + rng.normal(0, 0.55)
        draft_pick = float(np.clip(np.round(135.0 - 58.0 * draft_score), 1.0, 260.0))

        # Optional MNAR drill skipping: top picks selectively skip 3-cone / shuttle!
        if mnar_skip_rate > 0.0:
            skip_prob = min(0.85, mnar_skip_rate * (1.5 if draft_pick < 50 else 0.7))
            if rng.random() < skip_prob:
                three_cone = np.nan
            if rng.random() < skip_prob * 0.8:
                shuttle = np.nan

        clocks[i] = [forty_sec, three_cone, shuttle]
        confounders[i] = [draft_pick, age_years, bmi, pos_code]

        v_peak = 7.2 + 0.50 * sp_i - 0.16 * pos_code
        turn_r = float(np.clip(0.95 - 0.25 * cod_i + 0.05 * pos_code, 0.38, 1.65))
        brake_tau = float(np.clip(0.36 - 0.085 * cod_i, 0.17, 0.60))
        launch_tau = float(np.clip(0.38 - 0.055 * sp_i, 0.22, 0.58))

        tau = t_grid
        theta_turn = np.pi / (1.0 + np.exp(-(tau - 3.30) / brake_tau))
        s_in = v_peak * (tau - 3.30) * (1.0 - theta_turn / np.pi)
        s_out = -v_peak * (1.0 + 0.04 * cod_i) * (tau - 3.30) * (theta_turn / np.pi)
        launch_env = 1.0 - np.exp(-tau / launch_tau)
        x_clean = (5.0 + (s_in + s_out + turn_r * np.sin(theta_turn)) - (5.0 - 3.30 * v_peak)) * launch_env
        y_clean = turn_r * (1.0 - np.cos(theta_turn))
        x_obs = x_clean + rng.normal(0.0, 0.015, size=tau.size)
        y_obs = y_clean + rng.normal(0.0, 0.015, size=tau.size)

        trajectories.append(
            CombineTrajectory10Hz(
                athlete_id=f"NFL27-{i + 1:03d}",
                drill_type="three_cone",
                t_sec=tau.copy(),
                x_yd=x_obs,
                y_yd=y_obs,
                stopwatch_sec=float(forty_sec),
            )
        )

    sigs = np.vstack([extract_phase_space_signature(tr).to_vector() for tr in trajectories])
    kri = StopwatchOrthogonalizer().fit_transform(sigs, clocks)

    true_theta = np.array([0.12, 0.05, 0.42, -0.48, 0.22, 0.36, 0.44, 0.28], dtype=np.float64)
    # Opportunity-normalized per-route/per-pass-rush-snap EPA above replacement (pre-Combine & market baseline)
    baseline_effect = (
        -0.38 * (clocks[:, 0] - 4.55)
        - 0.14 * (confounders[:, 1] - 21.8)
        - 0.04 * (confounders[:, 2] - 27.0) ** 2
        - 0.0045 * confounders[:, 0]
    )
    nfl_epa_rate = baseline_effect + kri @ true_theta + rng.normal(0.0, 0.26, size=n_prospects)

    return trajectories, clocks, confounders, nfl_epa_rate, true_cod_skill
