"""Benchmarks for ungrafted-shampoo-lab.  Run: python3 benchmarks/bench_ungrafted.py

Default regime unless stated: 4 tasks, W 24x24, rank-6 task subspaces,
overlap 0.5 (3 of 6 directions shared), conflict 1.0 (targets sign-flipped
on shared directions), 80 full-batch steps/task.  forgetting = mean rise of
old-task loss by the end; plasticity = mean own-task loss right after its
training, normalised by its initial loss (lower = learned more).
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ungrafted_shampoo_lab.core import (Optimizer, make_tasks,
                                        protection_factor, summarize,
                                        task_grad, train)

SEEDS = 4


def run(kind, lr, seeds=SEEDS, steps=80, **task_kw):
    opt_kw = {k: task_kw.pop(k) for k in list(task_kw)
              if k in ("beta_stat", "eps", "beta1", "beta2")}
    noise = task_kw.pop("noise", 0.0)
    fs, ps, fa = [], [], []
    for seed in range(seeds):
        ts = make_tasks(np.random.default_rng(seed), **task_kw)
        r = train(ts, kind, lr=lr, steps_per_task=steps, seed=seed,
                  noise=noise, **opt_kw)
        s = summarize(r)
        fs.append(s["forgetting"])
        ps.append(s["plasticity"])
        fa.append(s["final_avg"])
    return np.mean(fs), np.mean(ps), np.mean(fa)


BASE = dict(n_tasks=4, overlap=0.5, conflict=1.0)


def table1_pareto():
    print("\n== 1. Pareto theo lr (forgetting @ plasticity), 80 bước/task ==")
    grids = {
        "adamw": [0.001, 0.002, 0.003, 0.005, 0.01, 0.02],
        "muon": [0.0005, 0.001, 0.002, 0.003, 0.005, 0.01],
        "shampoo_ema": [0.001, 0.002, 0.003, 0.005, 0.01],
        "shampoo_sum": [0.02, 0.04, 0.07, 0.1, 0.15, 0.25],
        "sum_grafted": [0.001, 0.002, 0.003, 0.005, 0.01],
        "ema_ungrafted": [0.003, 0.005, 0.01, 0.02, 0.04],
        "scale_only": [0.02, 0.04, 0.07, 0.1, 0.15, 0.25],
        "sgd": [0.01, 0.02, 0.04, 0.07, 0.12],
    }
    for kind, lrs in grids.items():
        pts = []
        for lr in lrs:
            f, p, _ = run(kind, lr, **BASE)
            pts.append((p, f))
        line = "  ".join(f"p={p:.3f}:f={f:.3f}" for p, f in sorted(pts))
        # interpolate forgetting at plasticity 0.25 and 0.10
        pts.sort()
        def interp(target):
            xs = [p for p, _ in pts]
            ys = [f for _, f in pts]
            return float(np.interp(target, xs, ys)) if min(xs) <= target <= max(xs) else float("nan")
        print(f"{kind:15s} f@p.25={interp(0.25):.3f} f@p.10={interp(0.10):.3f} | {line}")


def table2_overlap():
    print("\n== 2. Overlap subspace (lr cố định mỗi optimizer) ==")
    print("overlap | adamw f/p | muon f/p | shampoo_ema f/p | shampoo_sum f/p")
    for ov in [0.0, 0.25, 0.5, 0.75, 1.0]:
        cells = []
        for kind, lr in [("adamw", 0.003), ("muon", 0.002),
                         ("shampoo_ema", 0.003), ("shampoo_sum", 0.1)]:
            f, p, _ = run(kind, lr, n_tasks=4, overlap=ov, conflict=1.0)
            cells.append(f"{f:.3f}/{p:.3f}")
        print(f"{ov:7.2f} | " + " | ".join(cells))


def table3_conflict():
    print("\n== 3. Conflict trên hướng chung (0=đồng ý, 1=đảo dấu) ==")
    for cf in [0.0, 0.25, 0.5, 0.75, 1.0]:
        cells = []
        for kind, lr in [("adamw", 0.003), ("shampoo_sum", 0.1),
                         ("sum_grafted", 0.003), ("scale_only", 0.1)]:
            f, p, _ = run(kind, lr, n_tasks=4, overlap=0.5, conflict=cf)
            cells.append(f"{kind} {f:.3f}/{p:.3f}")
        print(f"conflict={cf:.2f} | " + " | ".join(cells))


def table4_beta():
    print("\n== 4. EMA beta_stat (grafted và ungrafted) vs sum ==")
    for beta in [0.8, 0.9, 0.95, 0.99, 0.999]:
        f1, p1, _ = run("shampoo_ema", 0.003, beta_stat=beta, **BASE)
        f2, p2, _ = run("ema_ungrafted", 0.01, beta_stat=beta, **BASE)
        print(f"beta={beta:<6} ema+graft f={f1:.3f} p={p1:.3f} | "
              f"ema ungrafted f={f2:.3f} p={p2:.3f}")
    f, p, _ = run("shampoo_sum", 0.1, **BASE)
    print(f"sum (beta=1)  shampoo_sum f={f:.3f} p={p:.3f}")


def table5_protection_decay():
    print("\n== 5. Hệ số bảo vệ hướng task 1 khi train task 2 dài ==")
    print("(nhỏ = preconditioner nén update dọc hướng cũ mạnh hơn)")
    for kind, lr, kw in [("shampoo_sum", 0.1, {}),
                         ("ema_ungrafted", 0.01, {"beta_stat": 0.9}),
                         ("ema_ungrafted", 0.01, {"beta_stat": 0.99}),
                         ("sum_frozen", 0.1, {})]:
        vals = []
        for seed in range(3):
            ts = make_tasks(np.random.default_rng(seed), n_tasks=2,
                            overlap=0.5, conflict=1.0)
            opt = Optimizer(kind, (24, 24), lr=lr, **kw)
            W = np.zeros((24, 24))
            for _ in range(80):
                W = W - lr * opt.step(task_grad(W, ts[0]))
            opt.on_task_boundary()
            row = [protection_factor(opt, ts[0])]
            done = 0
            for target in [80, 240, 800, 1600]:
                while done < target:
                    W = W - lr * opt.step(task_grad(W, ts[1]))
                    done += 1
                row.append(protection_factor(opt, ts[0]))
            vals.append(row)
        label = kind + (f" b={kw['beta_stat']}" if kw else "")
        print(f"{label:22s} " + "  ".join(f"{v:.4f}" for v in np.mean(vals, axis=0))
              + "   (0/80/240/800/1600 bước task 2)")


def table6_ablation():
    print("\n== 6. Tách scale vs geometry + reset/frozen ==")
    for kind, lr in [("shampoo_sum", 0.1), ("sum_grafted", 0.003),
                     ("scale_only", 0.1), ("ema_ungrafted", 0.01),
                     ("sum_reset", 0.1), ("sum_frozen", 0.1)]:
        f, p, fa = run(kind, lr, **BASE)
        print(f"{kind:15s} lr={lr:<6} forget={f:.3f} plast={p:.3f} final_avg={fa:.3f}")


def table7_horizon():
    print("\n== 7. Số bước/task (bảo vệ có sống sót khi train dài?) ==")
    for steps in [20, 40, 80, 160, 320, 640]:
        cells = []
        for kind, lr in [("adamw", 0.003), ("shampoo_sum", 0.1),
                         ("shampoo_ema", 0.003)]:
            f, p, _ = run(kind, lr, steps=steps, seeds=4, **BASE)
            cells.append(f"{kind} {f:.3f}/{p:.3f}")
        print(f"steps={steps:4d} | " + " | ".join(cells))


def table8_ntasks():
    print("\n== 8. Số task ==")
    for nt in [2, 4, 8]:
        cells = []
        for kind, lr in [("adamw", 0.003), ("muon", 0.002),
                         ("shampoo_sum", 0.1), ("sum_frozen", 0.1)]:
            f, p, fa = run(kind, lr, seeds=4, n_tasks=nt, overlap=0.5,
                           conflict=1.0)
            cells.append(f"{kind} f={f:.3f} p={p:.3f} avg={fa:.3f}")
        print(f"n_tasks={nt} | " + " | ".join(cells))


def table9_noise_eps():
    print("\n== 9. Nhiễu gradient và damping eps (shampoo_sum lr=0.1) ==")
    for noise in [0.0, 0.1, 0.3, 1.0, 3.0]:
        f, p, _ = run("shampoo_sum", 0.1, noise=noise, seeds=4, **BASE)
        f2, p2, _ = run("adamw", 0.003, noise=noise, seeds=4, **BASE)
        print(f"noise={noise:<4} sum f={f:.3f} p={p:.3f} | adamw f={f2:.3f} p={p2:.3f}")
    for eps in [1e-8, 1e-6, 1e-4, 1e-2, 1e-1, 1.0]:
        f, p, _ = run("shampoo_sum", 0.1, eps=eps, seeds=4, **BASE)
        print(f"eps={eps:<7g} sum f={f:.3f} p={p:.3f}")


def table10_return():
    print("\n== 10. Quay lại task 1 (A-B-A): học lại nhanh hay bị khoá? ==")
    for kind, lr in [("adamw", 0.003), ("muon", 0.002),
                     ("shampoo_ema", 0.003), ("shampoo_sum", 0.1),
                     ("sum_reset", 0.1)]:
        ratios = []
        for seed in range(4):
            ts = make_tasks(np.random.default_rng(seed), n_tasks=2,
                            overlap=0.5, conflict=1.0)
            seq = [ts[0], ts[1], ts[0]]
            r = train(seq, kind, lr=lr, steps_per_task=80, seed=seed)
            ratios.append(r["losses"][2, 0] / r["losses0"][0])
        print(f"{kind:15s} loss task1 sau A-B-A / loss ban đầu = {np.mean(ratios):.3f}")


if __name__ == "__main__":
    table1_pareto()
    table2_overlap()
    table3_conflict()
    table4_beta()
    table5_protection_decay()
    table6_ablation()
    table7_horizon()
    table8_ntasks()
    table9_noise_eps()
    table10_return()
