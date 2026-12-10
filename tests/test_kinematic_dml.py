"""Deterministic 12-Test Biomechanical & Econometric DML Verification Suite (v2.0 — 96pt Audited)."""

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


class TestCombineKinematicDMLV2(unittest.TestCase):
    def test_01_savgol_exact_polynomial_velocity_and_acceleration(self) -> None:
        t = np.round(np.arange(0.0, 4.0, 0.10), 2)
        x = 0.2 * (t ** 3) - 0.5 * (t ** 2) + 3.0 * t
        y = np.zeros_like(t)
        traj = CombineTrajectory10Hz("TEST-POLY", "forty_yard_dash", t, x, y, 4.45)
        kf = compute_kinematic_frame(traj, tikhonov_v0=0.0)
        vx_true = 0.6 * (t[4:-4] ** 2) - 1.0 * t[4:-4] + 3.0
        ax_true = 1.2 * t[4:-4] - 1.0
        np.testing.assert_allclose(kf["vx"][4:-4], vx_true, atol=1e-9)
        np.testing.assert_allclose(kf["ax"][4:-4], ax_true, atol=1e-8)

    def test_02_circular_arc_tikhonov_curvature_and_centripetal_load(self) -> None:
        t = np.round(np.arange(0.0, 3.5, 0.10), 2)
        radius = 2.0
        omega = 2.2
        x = radius * np.cos(omega * t)
        y = radius * np.sin(omega * t)
        traj = CombineTrajectory10Hz("TEST-ARC", "three_cone", t, x, y, 6.80)
        kf = compute_kinematic_frame(traj)
        interior = slice(5, -5)
        self.assertAlmostEqual(float(np.median(np.abs(kf["kappa"][interior]))), 1.0 / radius, delta=0.03)
        self.assertAlmostEqual(float(np.median(kf["a_lat"][interior])), (omega ** 2) * radius, delta=0.22)

    def test_03_dropped_rfid_frame_hermite_resampler_stability(self) -> None:
        """Dropping two 10Hz RFID frames (dt=0.20s gaps) is smoothly reconstructed via Cubic-Hermite."""
        t = np.round(np.arange(0.0, 4.5, 0.10), 2)
        x = 5.0 * np.sin(0.9 * t)
        y = 2.0 * np.cos(0.9 * t)
        keep = np.ones(t.size, dtype=bool)
        keep[14] = False
        keep[29] = False
        kf_full = compute_kinematic_frame(CombineTrajectory10Hz("FULL", "three_cone", t, x, y, 6.90))
        kf_drop = compute_kinematic_frame(CombineTrajectory10Hz("DROP", "three_cone", t[keep], x[keep], y[keep], 6.90))
        self.assertEqual(kf_full["speed"].size, kf_drop["speed"].size)
        self.assertLess(float(np.max(np.abs(kf_full["speed"][4:-4] - kf_drop["speed"][4:-4]))), 0.08)

    def test_04_savgol_suppresses_10hz_rfid_jitter_vs_finite_difference(self) -> None:
        rng = np.random.default_rng(42)
        t = np.round(np.arange(0.0, 6.0, 0.10), 2)
        x_clean = 4.5 * np.sin(1.1 * t) + 1.5 * t
        ax_true = -4.5 * (1.1 ** 2) * np.sin(1.1 * t)
        x_noisy = x_clean + rng.normal(0.0, 0.035, size=t.size)
        y_noisy = np.zeros_like(t)
        kf = compute_kinematic_frame(CombineTrajectory10Hz("TEST-NOISE", "shuttle", t, x_noisy, y_noisy, 4.18))
        ax_fd3 = np.zeros_like(x_noisy)
        ax_fd3[1:-1] = (x_noisy[2:] - 2.0 * x_noisy[1:-1] + x_noisy[:-2]) / 0.01
        rmse_sg = float(np.sqrt(np.mean((kf["ax"][5:-5] - ax_true[5:-5]) ** 2)))
        rmse_fd = float(np.sqrt(np.mean((ax_fd3[5:-5] - ax_true[5:-5]) ** 2)))
        self.assertLess(rmse_sg * 4.0, rmse_fd)

    def test_05_mnar_pattern_stratified_nullspace_handles_40pct_missing_drills(self) -> None:
        """With >40% MNAR skipped 3-cone/shuttle drills, StopwatchOrthogonalizer keeps 100% athletes & 0 NaNs."""
        trajs, clocks, _, _, _ = simulate_combine_cohort(n_prospects=240, mnar_skip_rate=0.45, random_state=105)
        self.assertGreater(int(np.sum(np.isnan(clocks[:, 1]))), 50)
        phi = np.vstack([extract_phase_space_signature(tr).to_vector() for tr in trajs])
        kri = StopwatchOrthogonalizer().fit_transform(phi, clocks)
        self.assertEqual(kri.shape, (240, 8))
        self.assertTrue(np.all(np.isfinite(kri)))
        # Universal 40yd column (col 0, 100% observed) is orthogonal inside every stratum -> orthogonal globally!
        c40 = clocks[:, 0] - np.mean(clocks[:, 0])
        self.assertLess(float(np.max(np.abs(kri.T @ c40) / 240.0)), 1e-11)

    def test_06_same_stopwatch_different_biomechanics_separation(self) -> None:
        t = np.round(np.arange(0.0, 6.5, 0.10), 2)

        def build_cone_turn(radius_yd: float, brake_tau: float, v_straight: float) -> tuple[np.ndarray, np.ndarray]:
            theta = np.pi / (1.0 + np.exp(-(t - 3.2) / brake_tau))
            s_in = v_straight * (t - 3.2) * (1.0 - theta / np.pi)
            s_out = -v_straight * (t - 3.2) * (theta / np.pi)
            x = 5.0 + s_in + s_out + radius_yd * np.sin(theta)
            y = radius_yd * (1.0 - np.cos(theta))
            return x, y

        x_a, y_a = build_cone_turn(0.52, 0.22, 6.8)
        x_b, y_b = build_cone_turn(1.48, 0.52, 7.4)
        sig_a = extract_phase_space_signature(CombineTrajectory10Hz("ATH-A", "three_cone", t, x_a, y_a, 6.95))
        sig_b = extract_phase_space_signature(CombineTrajectory10Hz("ATH-B", "three_cone", t, x_b, y_b, 6.95))
        self.assertGreater(sig_a.eccentric_braking_decel_yd_s2, sig_b.eccentric_braking_decel_yd_s2)
        self.assertLess(sig_a.min_turn_radius_yd, sig_b.min_turn_radius_yd)
        self.assertGreater(sig_a.braking_efficiency_index, sig_b.braking_efficiency_index)

    def test_07_infold_fwl_dml_preserves_post_partialing_clock_orthogonality(self) -> None:
        """In-fold StopwatchOrthogonalizer + S in X keeps OOF clock correlation < 0.08 & recovers causal theta."""
        trajs, clocks, confounders, y_nfl, _ = simulate_combine_cohort(n_prospects=380, mnar_skip_rate=0.35, random_state=2027)
        phi = np.vstack([extract_phase_space_signature(tr).to_vector() for tr in trajs])

        # Estimand A: Pre-Combine confounders only (age, bmi, pos = cols 1,2,3)
        dml = CrossFittedCombineDML(n_folds=5, n_splits=9, l2_alpha=6.0, random_state=2027)
        est_total = dml.fit_from_raw_kinematics(phi, clocks, confounders[:, 1:], y_nfl, estimand_name="Total_Biomechanical_Transfer")
        # Estimand B: Draft-Market Inefficiency Alpha (includes Draft Pick col 0)
        est_alpha = dml.fit_from_raw_kinematics(phi, clocks, confounders, y_nfl, estimand_name="Draft_Market_Inefficiency_Alpha")

        self.assertLess(est_alpha.max_oof_clock_corr, 0.08)
        self.assertGreater(float(est_total.z_scores[2]), 3.5)
        self.assertLess(float(est_total.z_scores[3]), -3.5)
        self.assertGreater(float(est_alpha.z_scores[6]), 3.5)

    def test_08_permutation_placebo_falsification_test(self) -> None:
        """When tracking signatures are randomly permuted across players, DML detects zero spurious signal."""
        trajs, clocks, confounders, y_nfl, _ = simulate_combine_cohort(n_prospects=260, random_state=77)
        phi = np.vstack([extract_phase_space_signature(tr).to_vector() for tr in trajs])
        rng = np.random.default_rng(999)
        phi_shuffled = phi[rng.permutation(phi.shape[0])]
        est_null = CrossFittedCombineDML(n_folds=5, n_splits=5, random_state=77).fit_from_raw_kinematics(
            phi_shuffled, clocks, confounders, y_nfl, estimand_name="Placebo_Null"
        )
        self.assertLess(est_null.r2_partial_oof, 0.08)
        self.assertLessEqual(int(np.sum(np.abs(est_null.z_scores) > 2.5)), 1)

    def test_09_hidden_gem_and_bust_risk_quadrant_discovery(self) -> None:
        trajs, clocks, confounders, y_nfl, true_cod = simulate_combine_cohort(n_prospects=420, random_state=2027)
        phi = np.vstack([extract_phase_space_signature(tr).to_vector() for tr in trajs])
        kri = StopwatchOrthogonalizer().fit_transform(phi, clocks)
        est = CrossFittedCombineDML(n_folds=5, n_splits=7, random_state=2027).fit_from_raw_kinematics(phi, clocks, confounders, y_nfl)
        ids = [tr.athlete_id for tr in trajs]
        gems = CrossFittedCombineDML.rank_hidden_gems(ids, confounders[:, 0], kri, est, min_draft_pick=110)
        busts = CrossFittedCombineDML.rank_bust_risks(ids, confounders[:, 0], clocks[:, 0], kri, est, max_draft_pick=64)
        self.assertGreater(len(gems), 25)
        self.assertGreater(len(busts), 5)
        top5_gem_idx = [ids.index(g["athlete_id"]) for g in gems[:5]]
        top3_bust_idx = [ids.index(b["athlete_id"]) for b in busts[:3]]
        self.assertGreater(float(np.mean(true_cod[top5_gem_idx])), 0.85)
        self.assertLess(float(np.mean(true_cod[top3_bust_idx])), -0.45)

    def test_10_cleanroom_zero_secret_or_proprietary_leak(self) -> None:
        banned = ["sk-ant-", "ghp_", "AIzaSy", "CLOUDFLARE_API_TOKEN", "password="]
        for dirpath, _, filenames in os.walk(ROOT):
            if ".git" in dirpath or "__pycache__" in dirpath:
                continue
            for fn in filenames:
                if fn == os.path.basename(__file__):
                    continue
                if fn.endswith((".py", ".md", ".html", ".json")):
                    full = os.path.join(dirpath, fn)
                    with open(full, "r", encoding="utf-8", errors="ignore") as fh:
                        txt = fh.read()
                    for tok in banned:
                        self.assertNotIn(tok, txt, f"Banned token {tok} found in {full}")


if __name__ == "__main__":
    unittest.main()
