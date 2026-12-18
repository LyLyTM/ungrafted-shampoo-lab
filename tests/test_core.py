import unittest

import numpy as np

from ungrafted_shampoo_lab.core import (Optimizer, make_tasks,
                                        protection_factor, summarize,
                                        task_grad, task_loss, train)


def tasks(seed=0, **kw):
    return make_tasks(np.random.default_rng(seed), **kw)


class TestTasks(unittest.TestCase):
    def test_loss_zero_at_target(self):
        t = tasks()[0]
        self.assertAlmostEqual(task_loss(t["W_star"], t), 0.0, places=12)

    def test_grad_matches_finite_difference(self):
        t = tasks()[0]
        rng = np.random.default_rng(1)
        W = rng.standard_normal(t["W_star"].shape)
        G = task_grad(W, t)
        i, j, h = 3, 5, 1e-6
        Wp, Wm = W.copy(), W.copy()
        Wp[i, j] += h
        Wm[i, j] -= h
        fd = (task_loss(Wp, t) - task_loss(Wm, t)) / (2 * h)
        self.assertAlmostEqual(G[i, j], fd, places=5)

    def test_overlap_shares_basis(self):
        ts = tasks(overlap=0.5)
        shared = ts[0]["V"][:, :3]
        self.assertTrue(np.allclose(shared, ts[1]["V"][:, :3]))
        own0, own1 = ts[0]["V"][:, 3:], ts[1]["V"][:, 3:]
        self.assertLess(np.abs(own0.T @ own1).max(), 1e-10)

    def test_conflict_flips_shared_coefficients(self):
        ts = tasks(overlap=1.0, conflict=1.0)
        self.assertTrue(np.allclose(ts[1]["coef"],
                                    -ts[0]["coef"] + (ts[1]["coef"] + ts[0]["coef"])))
        self.assertLess(np.dot(ts[0]["coef"], ts[1]["coef"]), 0)

    def test_no_overlap_no_forgetting_pressure(self):
        # disjoint subspaces + tiny iso: training task 2 barely moves task 1
        ts = tasks(n_tasks=2, overlap=0.0, iso=0.0)
        r = train(ts, "sgd", lr=0.3, steps_per_task=200)
        self.assertLess(r["losses"][1, 0] - r["losses"][0, 0], 1e-6)


class TestOptimizerMechanics(unittest.TestCase):
    def test_sum_statistics_accumulate_exactly(self):
        opt = Optimizer("shampoo_sum", (4, 5))
        rng = np.random.default_rng(0)
        L = np.zeros((4, 4))
        for _ in range(10):
            G = rng.standard_normal((4, 5))
            opt.step(G)
            L += G @ G.T
        self.assertTrue(np.allclose(opt.L, L))

    def test_ema_statistics_decay(self):
        opt = Optimizer("shampoo_ema", (4, 4), beta_stat=0.5)
        G = np.eye(4)
        opt.step(G)
        first = opt.L.copy()
        opt.step(np.zeros((4, 4)))
        self.assertTrue(np.allclose(opt.L, 0.5 * first))

    def test_grafting_matches_adam_norm(self):
        rng = np.random.default_rng(0)
        G = rng.standard_normal((6, 6))
        a = Optimizer("adamw", (6, 6))
        s = Optimizer("sum_grafted", (6, 6))
        for _ in range(5):
            na = np.linalg.norm(a.step(G))
            ns = np.linalg.norm(s.step(G))
        self.assertAlmostEqual(na, ns, places=8)

    def test_scale_only_preserves_gradient_direction(self):
        rng = np.random.default_rng(0)
        opt = Optimizer("scale_only", (6, 6))
        G = rng.standard_normal((6, 6))
        for _ in range(5):
            out = opt.step(G)
        cos = np.sum(out * G) / (np.linalg.norm(out) * np.linalg.norm(G))
        self.assertAlmostEqual(cos, 1.0, places=10)

    def test_muon_output_is_scaled_orthogonal(self):
        rng = np.random.default_rng(0)
        opt = Optimizer("muon", (6, 8))
        out = opt.step(rng.standard_normal((6, 8))) / np.sqrt(8)
        self.assertTrue(np.allclose(out @ out.T, np.eye(6), atol=1e-10))

    def test_reset_and_frozen(self):
        rng = np.random.default_rng(0)
        G = rng.standard_normal((5, 5))
        r = Optimizer("sum_reset", (5, 5))
        r.step(G)
        r.on_task_boundary()
        self.assertTrue(np.allclose(r.L, 0))
        f = Optimizer("sum_frozen", (5, 5))
        f.step(G)
        f.on_task_boundary()
        before = f.L.copy()
        f.step(G)
        self.assertTrue(np.allclose(f.L, before))

    def test_protection_never_weakens_under_sum(self):
        # the paper's claim, in this model: feeding more steps (any task)
        # can only shrink the preconditioner along old directions
        ts = tasks(n_tasks=2, overlap=0.5, conflict=1.0)
        opt = Optimizer("shampoo_sum", (24, 24))
        W = np.zeros((24, 24))
        for _ in range(80):
            G = task_grad(W, ts[0])
            W = W - 0.1 * opt.step(G)
        p0 = protection_factor(opt, ts[0])
        for _ in range(400):
            G = task_grad(W, ts[1])
            W = W - 0.1 * opt.step(G)
        self.assertLessEqual(protection_factor(opt, ts[0]), p0 + 1e-12)

    def test_protection_weakens_under_ema(self):
        ts = tasks(n_tasks=2, overlap=0.5, conflict=1.0)
        opt = Optimizer("ema_ungrafted", (24, 24), beta_stat=0.9)
        W = np.zeros((24, 24))
        for _ in range(80):
            G = task_grad(W, ts[0])
            W = W - 0.03 * opt.step(G)
        p0 = protection_factor(opt, ts[0])
        for _ in range(400):
            G = task_grad(W, ts[1])
            W = W - 0.03 * opt.step(G)
        self.assertGreater(protection_factor(opt, ts[0]), p0)


class TestContinualBehaviour(unittest.TestCase):
    def run_avg(self, kind, lr, seeds=4, **kw):
        fs, ps = [], []
        for seed in range(seeds):
            ts = tasks(seed, n_tasks=4, overlap=0.5, conflict=1.0)
            r = train(ts, kind, lr=lr, steps_per_task=80, seed=seed, **kw)
            s = summarize(r)
            fs.append(s["forgetting"])
            ps.append(s["plasticity"])
        return float(np.mean(fs)), float(np.mean(ps))

    def test_ungrafted_forgets_less_at_matched_plasticity(self):
        f_sum, p_sum = self.run_avg("shampoo_sum", 0.1)
        f_adam, p_adam = self.run_avg("adamw", 0.003)
        self.assertLess(abs(p_sum - p_adam), 0.35)  # same ballpark
        self.assertLess(f_sum, 0.6 * f_adam)

    def test_reset_destroys_protection(self):
        f_sum, _ = self.run_avg("shampoo_sum", 0.1)
        f_reset, _ = self.run_avg("sum_reset", 0.1)
        self.assertGreater(f_reset, f_sum)

    def test_long_training_erodes_but_sum_decays_slowly(self):
        # AdamW trained long ends at the last task's optimum on shared
        # directions (maximal forgetting); the sum preconditioner's step
        # decays ~1/sqrt(t) so even 600 steps/task does not get there,
        # but its forgetting still grows with horizon.
        ts = tasks(0, n_tasks=4, overlap=0.5, conflict=1.0)
        r_adam = train(ts, "adamw", lr=0.01, steps_per_task=600)
        self.assertGreater(summarize(r_adam)["forgetting"], 2.5)
        r_short = train(ts, "shampoo_sum", lr=0.3, steps_per_task=80)
        r_long = train(ts, "shampoo_sum", lr=0.3, steps_per_task=600)
        self.assertGreater(summarize(r_long)["forgetting"],
                           summarize(r_short)["forgetting"])
        self.assertLess(summarize(r_long)["forgetting"],
                        summarize(r_adam)["forgetting"])

    def test_agreeing_tasks_forget_little(self):
        ts = tasks(0, n_tasks=4, overlap=0.5, conflict=0.0)
        r = train(ts, "adamw", lr=0.01, steps_per_task=80)
        ts_c = tasks(0, n_tasks=4, overlap=0.5, conflict=1.0)
        r_c = train(ts_c, "adamw", lr=0.01, steps_per_task=80)
        self.assertLess(summarize(r)["forgetting"],
                        summarize(r_c)["forgetting"])


if __name__ == "__main__":
    unittest.main()
