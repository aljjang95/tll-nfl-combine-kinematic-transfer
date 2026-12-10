"""Deterministic Unit & Causal Recovery Test Suite for 10Hz Combine Kinematic DML."""

from __future__ import annotations

import os
import sys
import unittest
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from combine_dml import (
    CombineTrajectory10Hz,
    PhaseSpaceSignature,
    extract_phase_space_signature,
    StopwatchOrthogonalizer,
    CrossFittedCombineDML,
    simulate_combine_cohort,
)
from combine_dml.kinematic_dml import compute_kinematic_frame


class TestCombineKinematicDML(unittest.TestCase):
    def test_1_savgol_exact_polynomial_velocity_and_acceleration(self) -> None:
        """Zero-phase 7-point quartic Savitzky-Golay recovers exact cubic motion derivatives."""
        t = np.round(np.arange(0.0, 4.0, 0.10), 2)
        # Exact cubic trajectory x(t) = 0.2*t^3 - 0.5*t^2 + 3.0*t, y(t) = 0.0
        x = 0.2 * (t ** 3) - 0.5 * (t ** 2) + 3.0 * t
        y = np.zeros_like(t)
        traj = CombineTrajectory10Hz("TEST-POLY", "forty_yard_dash", t, x, y, 4.45)
        kf = compute_kinematic_frame(traj)
        # Interior points [4:-4] must match analytical dx/dt = 0.6*t^2 - 1.0*t + 3.0 and d2x/dt2 = 1.2*t - 1.0
        vx_true = 0.6 * (t[4:-4] ** 2) - 1.0 * t[4:-4] + 3.0
        ax_true = 1.2 * t[4:-4] - 1.0
        np.testing.assert_allclose(kf["vx"][4:-4], vx_true, atol=1e-9)
        np.testing.assert_allclose(kf["ax"][4:-4], ax_true, atol=1e-8)

    def test_2_circular_arc_curvature_and_centripetal_load(self) -> None:
        """Curvature estimator recovers 1/R and centripetal load v^2/R on uniform circular CoD arc."""
        t = np.round(np.arange(0.0, 3.5, 0.10), 2)
        radius = 2.0  # yards
        omega = 2.2   # rad/s -> speed = 4.4 yd/s, a_lat = 9.68 yd/s^2
        x = radius * np.cos(omega * t)
        y = radius * np.sin(omega * t)
        traj = CombineTrajectory10Hz("TEST-ARC", "three_cone", t, x, y, 6.80)
        kf = compute_kinematic_frame(traj)
        interior = slice(5, -5)
        self.assertAlmostEqual(float(np.median(np.abs(kf["kappa"][interior]))), 1.0 / radius, delta=0.025)
        self.assertAlmostEqual(float(np.median(kf["a_lat"][interior])), (omega ** 2) * radius, delta=0.18)

    def test_3_savgol_suppresses_10hz_rfid_jitter_vs_finite_difference(self) -> None:
        """Savitzky-Golay acceleration RMSE under 10Hz RFID jitter beats raw 3-pt 2nd finite differences by >4x."""
        rng = np.random.default_rng(42)
        t = np.round(np.arange(0.0, 6.0, 0.10), 2)
        x_clean = 4.5 * np.sin(1.1 * t) + 1.5 * t
        ax_true = -4.5 * (1.1 ** 2) * np.sin(1.1 * t)
        x_noisy = x_clean + rng.normal(0.0, 0.035, size=t.size)
        y_noisy = np.zeros_like(t)

        traj = CombineTrajectory10Hz("TEST-NOISE", "twenty_yard_shuttle", t, x_noisy, y_noisy, 4.18)
        kf = compute_kinematic_frame(traj)
        # Raw 3-point centered 2nd finite difference: (x[t+dt] - 2*x[t] + x[t-dt]) / dt^2
        ax_fd3 = np.zeros_like(x_noisy)
        ax_fd3[1:-1] = (x_noisy[2:] - 2.0 * x_noisy[1:-1] + x_noisy[:-2]) / (0.10 ** 2)

        rmse_sg = float(np.sqrt(np.mean((kf["ax"][5:-5] - ax_true[5:-5]) ** 2)))
        rmse_fd = float(np.sqrt(np.mean((ax_fd3[5:-5] - ax_true[5:-5]) ** 2)))
        self.assertLess(rmse_sg * 4.0, rmse_fd)

    def test_4_stopwatch_orthogonalizer_enforces_exact_nullspace(self) -> None:
        """Kinematic Residual Index (KRI) has zero linear correlation with all stopwatch timers."""
        trajs, clocks, _, _, _ = simulate_combine_cohort(n_prospects=180, random_state=101)
        phi = np.vstack([extract_phase_space_signature(tr).to_vector() for tr in trajs])
        kri = StopwatchOrthogonalizer().fit_transform(phi, clocks)

        self.assertEqual(kri.shape, (180, 8))
        # Check sample mean ~0, unit sample std ~1, and max correlation with clocks < 1e-11
        np.testing.assert_allclose(np.mean(kri, axis=0), np.zeros(8), atol=1e-11)
        np.testing.assert_allclose(np.std(kri, axis=0, ddof=1), np.ones(8), atol=1e-11)
        for j in range(clocks.shape[1]):
            clk_centered = clocks[:, j] - np.mean(clocks[:, j])
            dots = np.abs(kri.T @ clk_centered) / 180.0
            self.assertLess(float(np.max(dots)), 1e-11)

    def test_5_same_stopwatch_different_biomechanics_separation(self) -> None:
        """Two prospects with identical 6.95s 3-cone times but tighter cut vs wider rounding arc separate cleanly."""
        t = np.round(np.arange(0.0, 6.5, 0.10), 2)

        def build_cone_turn(radius_yd: float, brake_tau: float, v_straight: float) -> tuple[np.ndarray, np.ndarray]:
            # Smooth C^infinity approach along +x into a true geometric 180-deg turn of radius R around t=3.2s
            theta = np.pi / (1.0 + np.exp(-(t - 3.2) / brake_tau))
            # Before turn (theta -> 0): sprint along +x; during turn (0..pi): semi-circle of radius R; after (theta -> pi): sprint back
            s_in = v_straight * (t - 3.2) * (1.0 - theta / np.pi)
            s_out = -v_straight * (t - 3.2) * (theta / np.pi)
            x = 5.0 + s_in + s_out + radius_yd * np.sin(theta)
            y = radius_yd * (1.0 - np.cos(theta))
            return x, y

        # Athlete A: sharp eccentric braking (tau=0.22s) + tight 0.52 yd apex turn radius
        x_a, y_a = build_cone_turn(radius_yd=0.52, brake_tau=0.22, v_straight=6.8)
        # Athlete B: gradual coasting turn (tau=0.52s) + wide 1.48 yd rounding arc, higher straight speed (7.4 yd/s)
        x_b, y_b = build_cone_turn(radius_yd=1.48, brake_tau=0.52, v_straight=7.4)

        sig_a = extract_phase_space_signature(CombineTrajectory10Hz("ATH-A", "three_cone", t, x_a, y_a, 6.95))
        sig_b = extract_phase_space_signature(CombineTrajectory10Hz("ATH-B", "three_cone", t, x_b, y_b, 6.95))

        self.assertGreater(sig_a.eccentric_braking_decel_yd_s2, sig_b.eccentric_braking_decel_yd_s2)
        self.assertLess(sig_a.min_turn_radius_yd, sig_b.min_turn_radius_yd)
        self.assertGreater(sig_a.braking_efficiency_index, sig_b.braking_efficiency_index)

    def test_6_cross_fitted_dml_recovers_debiased_causal_transfer(self) -> None:
        """Cross-fitted Neyman-orthogonal DML recovers true biomechanical causal signs & beats confounded OLS."""
        trajs, clocks, confounders, y_nfl, _ = simulate_combine_cohort(n_prospects=420, random_state=2027)
        phi = np.vstack([extract_phase_space_signature(tr).to_vector() for tr in trajs])
        kri = StopwatchOrthogonalizer().fit_transform(phi, clocks)

        dml = CrossFittedCombineDML(n_folds=5, l2_alpha=6.0, random_state=2027)
        est = dml.fit_estimate(kri, confounders, y_nfl, feature_names=PhaseSpaceSignature.feature_names())

        true_theta = np.array([0.12, 0.05, 0.42, -0.48, 0.22, 0.36, 0.44, 0.28], dtype=np.float64)
        dml_err = float(np.linalg.norm(est.theta_dml - true_theta))
        self.assertLess(dml_err, 0.16)
        self.assertGreater(est.r2_partial_oof, 0.45)
        # Key CoD mechanics (eccentric braking col 2, negative turn radius col 3, BEI col 6) must be highly significant
        self.assertGreater(float(est.z_scores[2]), 4.0)
        self.assertLess(float(est.z_scores[3]), -4.0)
        self.assertGreater(float(est.z_scores[6]), 4.0)

    def test_7_hidden_gem_day3_prospect_discovery(self) -> None:
        """Hidden-gem ranker surfaces Day-3 prospects whose true CoD skill exceeds cohort average by >1.0 sigma."""
        trajs, clocks, confounders, y_nfl, true_cod = simulate_combine_cohort(n_prospects=420, random_state=2027)
        phi = np.vstack([extract_phase_space_signature(tr).to_vector() for tr in trajs])
        kri = StopwatchOrthogonalizer().fit_transform(phi, clocks)
        est = CrossFittedCombineDML(n_folds=5, random_state=2027).fit_estimate(
            kri, confounders, y_nfl, feature_names=PhaseSpaceSignature.feature_names()
        )
        ids = [tr.athlete_id for tr in trajs]
        gems = CrossFittedCombineDML.rank_hidden_gems(ids, confounders[:, 0], kri, est, min_draft_pick=110)
        self.assertGreater(len(gems), 25)
        top5_indices = [ids.index(g["athlete_id"]) for g in gems[:5]]
        self.assertGreater(float(np.mean(true_cod[top5_indices])), 0.85)

    def test_8_cleanroom_zero_secret_or_proprietary_leak(self) -> None:
        """Repository contains zero credentials, private tokens, or internal endpoints."""
        banned = ["sk-ant-", "ghp_", "AIzaSy", "CLOUDFLARE_API_TOKEN", "password="]
        for dirpath, _, filenames in os.walk(ROOT):
            if ".git" in dirpath or "__pycache__" in dirpath:
                continue
            for fn in filenames:
                if fn == "test_kinematic_dml.py":
                    continue
                if fn.endswith((".py", ".md", ".html", ".json")):
                    full = os.path.join(dirpath, fn)
                    with open(full, "r", encoding="utf-8", errors="ignore") as fh:
                        txt = fh.read()
                    for tok in banned:
                        self.assertNotIn(tok, txt, f"Banned token {tok} found in {full}")


if __name__ == "__main__":
    unittest.main()
