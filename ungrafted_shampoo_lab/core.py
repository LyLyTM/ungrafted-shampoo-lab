"""Toy simulation of Ungrafted Shampoo as implicit protection against
catastrophic forgetting (arXiv:2612.16785).

Model: a single matrix parameter W (m x n) trained sequentially on tasks
    loss_t(W) = 0.5 * E_x || (W - W*_t) x ||^2,   x ~ N(0, Sigma_t)
so the exact gradient is G = (W - W*_t) Sigma_t.  Each task lives on a
low-rank input subspace (columns of V_t); tasks can share basis directions
(overlap) and their targets can agree or conflict on the shared part.
This makes forgetting/plasticity exactly measurable, no sampling of data
needed except optional gradient noise.

Optimizers compared:
  - adamw          elementwise Adam (EMA m, v), no weight decay by default
  - muon           orthogonalised momentum (U V^T of the momentum buffer)
  - shampoo_ema    practical Shampoo: EMA statistics + grafting (rescale the
                   preconditioned step to the Adam step norm)
  - shampoo_sum    Ungrafted Shampoo: statistics are a plain SUM over all
                   steps, preconditioned step used as-is (no grafting)
  - sum_grafted    sum statistics but grafted  -> geometry only, no scale
  - ema_ungrafted  EMA statistics, no grafting  -> isolates grafting
  - scale_only     isotropic preconditioner whose norm matches the ungrafted
                   step norm each step (direction = raw gradient) -> scale only
  - sum_reset      ungrafted but statistics reset at each task boundary
  - sum_frozen     ungrafted but statistics frozen after the first task

Shampoo preconditioner: P = L^{-1/4} G R^{-1/4} with
L = sum/EMA of G G^T, R = sum/EMA of G^T G, plus eps*I damping.
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------- tasks
def make_tasks(rng, n_tasks=4, m=24, n=24, rank=6, overlap=0.5,
               conflict=0.0, iso=0.02, target_scale=1.0, eig_decay=0.7):
    """Sequential quadratic tasks with controllable subspace overlap.

    overlap: fraction of each task's input basis shared with a common pool.
    conflict: on shared directions, task t's target coefficients are
        (1-2*conflict)**t * coef_0 + noise, so conflict=0 -> all tasks agree
        on the shared subspace (no forgetting pressure there), conflict=1 ->
        sign alternates every task (each new task maximally conflicts with
        the previous one), conflict=0.5 -> shared coefficients are pure noise.
    Returns list of dicts with W_star, Sigma, V (input basis), U (output basis).
    """
    shared_k = int(round(rank * overlap))
    own_k = rank - shared_k
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    shared_V = q[:, :shared_k] if shared_k else np.zeros((n, 0))
    qu, _ = np.linalg.qr(rng.standard_normal((m, m)))
    shared_U = qu[:, :shared_k] if shared_k else np.zeros((m, 0))

    pool_V, pool_U = q[:, shared_k:], qu[:, shared_k:]

    def own_basis(shared, pool, dim, t):
        if not own_k:
            return np.zeros((dim, 0))
        if (t + 1) * own_k <= pool.shape[1]:
            return pool[:, t * own_k:(t + 1) * own_k]
        # pool exhausted (many tasks): random basis orthogonal to shared part
        A = rng.standard_normal((dim, own_k))
        if shared.shape[1]:
            A = A - shared @ (shared.T @ A)
        basis, _ = np.linalg.qr(A)
        return basis

    lam = eig_decay ** np.arange(rank)
    tasks = []
    base_coef = None
    for t in range(n_tasks):
        V = np.hstack([shared_V, own_basis(shared_V, pool_V, n, t)])
        U = np.hstack([shared_U, own_basis(shared_U, pool_U, m, t)])
        coef = rng.standard_normal(rank)
        if t == 0:
            base_coef = coef.copy()
        elif shared_k:
            agree = (1.0 - 2.0 * conflict) ** t * base_coef[:shared_k]
            coef[:shared_k] = agree + 0.3 * rng.standard_normal(shared_k)
        coef = coef * (np.sqrt(rank) / np.linalg.norm(coef))
        W_star = target_scale * (U * coef) @ V.T
        Sigma = (V * lam) @ V.T + iso * np.eye(n)
        tasks.append(dict(W_star=W_star, Sigma=Sigma, V=V, U=U, coef=coef))
    return tasks


def task_loss(W, task):
    D = W - task["W_star"]
    return 0.5 * float(np.trace(D @ task["Sigma"] @ D.T))


def task_grad(W, task):
    return (W - task["W_star"]) @ task["Sigma"]


# ---------------------------------------------------------------- helpers
def _inv_root_psd(A, power):
    """A^{-power} for symmetric PSD A via eigendecomposition."""
    A = 0.5 * (A + A.T)
    w, Q = np.linalg.eigh(A)
    w = np.maximum(w, 0.0)
    return (Q * w ** (-power)) @ Q.T


def _orth(M):
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    return U @ Vt


class Optimizer:
    """One optimizer instance; call step(G) -> update direction (pre-lr),
    and on_task_boundary() between tasks."""

    def __init__(self, kind, shape, lr=0.1, beta1=0.9, beta2=0.999,
                 beta_stat=0.9, eps=1e-4, weight_decay=0.0):
        self.kind = kind
        self.shape = shape
        self.lr = lr
        self.beta1, self.beta2, self.beta_stat = beta1, beta2, beta_stat
        self.eps = eps
        self.weight_decay = weight_decay
        self.t = 0
        self.task_idx = 0
        self.m = np.zeros(shape)
        self.v = np.zeros(shape)
        self.mom = np.zeros(shape)
        self.L = np.zeros((shape[0], shape[0]))
        self.R = np.zeros((shape[1], shape[1]))
        self.frozen = False

    # -- pieces ---------------------------------------------------------
    def _adam_dir(self, G):
        self.m = self.beta1 * self.m + (1 - self.beta1) * G
        self.v = self.beta2 * self.v + (1 - self.beta2) * G * G
        mh = self.m / (1 - self.beta1 ** self.t)
        vh = self.v / (1 - self.beta2 ** self.t)
        return mh / (np.sqrt(vh) + 1e-8)

    def _update_stats(self, G):
        if self.frozen:
            return
        if self.kind in ("shampoo_sum", "sum_grafted", "scale_only",
                         "sum_reset", "sum_frozen"):
            self.L += G @ G.T
            self.R += G.T @ G
        else:  # EMA statistics
            b = self.beta_stat
            self.L = b * self.L + (1 - b) * (G @ G.T)
            self.R = b * self.R + (1 - b) * (G.T @ G)

    def _preconditioned(self, G):
        m, n = self.shape
        Lp = _inv_root_psd(self.L + self.eps * np.eye(m), 0.25)
        Rp = _inv_root_psd(self.R + self.eps * np.eye(n), 0.25)
        return Lp @ G @ Rp

    # -- main -----------------------------------------------------------
    def step(self, G):
        self.t += 1
        k = self.kind
        if k == "adamw":
            return self._adam_dir(G)
        if k == "muon":
            self.mom = self.beta1 * self.mom + G
            return _orth(self.mom) * np.sqrt(max(self.shape))
        if k == "sgd":
            return G
        # shampoo family: adam state kept in parallel for grafting target
        adam_dir = self._adam_dir(G)
        self._update_stats(G)
        P = self._preconditioned(G)
        if k in ("shampoo_ema", "sum_grafted"):
            nP, nA = np.linalg.norm(P), np.linalg.norm(adam_dir)
            return P * (nA / nP) if nP > 0 else P
        if k == "scale_only":
            nP, nG = np.linalg.norm(P), np.linalg.norm(G)
            return G * (nP / nG) if nG > 0 else G
        return P  # shampoo_sum, ema_ungrafted, sum_reset, sum_frozen

    def on_task_boundary(self):
        self.task_idx += 1
        if self.kind == "sum_reset":
            self.L[:] = 0.0
            self.R[:] = 0.0
        if self.kind == "sum_frozen" and self.task_idx >= 1:
            self.frozen = True


OPTIMIZERS = ["adamw", "muon", "shampoo_ema", "shampoo_sum",
              "sum_grafted", "ema_ungrafted", "scale_only",
              "sum_reset", "sum_frozen", "sgd"]


# ---------------------------------------------------------------- training
def train(tasks, kind, lr, steps_per_task=300, seed=0, noise=0.0,
          W0=None, return_history=False, **opt_kw):
    """Train sequentially; return per-task loss matrix.

    losses[i, j] = loss on task j measured right after finishing task i
    (row -1 convention handled by caller via losses0).  Also returns the
    loss on every task before any training.
    """
    rng = np.random.default_rng(seed)
    m, n = tasks[0]["W_star"].shape
    W = np.zeros((m, n)) if W0 is None else W0.copy()
    opt = Optimizer(kind, (m, n), lr=lr, **opt_kw)
    losses0 = np.array([task_loss(W, t) for t in tasks])
    losses = np.zeros((len(tasks), len(tasks)))
    hist = []
    for i, task in enumerate(tasks):
        if i > 0:
            opt.on_task_boundary()
        for s in range(steps_per_task):
            G = task_grad(W, task)
            if noise > 0:
                G = G + noise * rng.standard_normal(G.shape) / np.sqrt(m)
            upd = opt.step(G)
            W = W - lr * upd
            if not np.all(np.isfinite(W)) or np.linalg.norm(W) > 1e8:
                losses[i:] = np.inf
                out = dict(losses=losses, losses0=losses0, W=W, opt=opt,
                           diverged=True)
                if return_history:
                    out["history"] = hist
                return out
            if opt.weight_decay:
                W = W - lr * opt.weight_decay * W
            if return_history:
                hist.append((i, s, np.linalg.norm(upd)))
        losses[i] = [task_loss(W, t) for t in tasks]
    out = dict(losses=losses, losses0=losses0, W=W, opt=opt)
    if return_history:
        out["history"] = hist
    return out


def summarize(res):
    """forgetting = mean over old tasks of (final loss - loss right after
    that task was trained); plasticity = mean final-task-relative loss of
    each task right after its own training, normalised by initial loss."""
    L, L0 = res["losses"], res["losses0"]
    T = L.shape[0]
    forgetting = float(np.mean([L[-1, j] - L[j, j] for j in range(T - 1)])) \
        if T > 1 else 0.0
    plasticity = float(np.mean([L[j, j] / L0[j] for j in range(T)]))
    final_avg = float(np.mean(L[-1] / L0))
    return dict(forgetting=forgetting, plasticity=plasticity,
                final_avg=final_avg)


def protection_factor(opt, task):
    """How much the current preconditioner shrinks a unit gradient lying in
    the task's subspace vs an isotropic reference.

    For each shared basis pair (u_i, v_i) of the task, feed G = u_i v_i^T
    through L^{-1/4} . R^{-1/4} and measure the output norm (input norm 1).
    Returns mean over directions.  Smaller = stronger protection.
    """
    m, n = opt.shape
    Lp = _inv_root_psd(opt.L + opt.eps * np.eye(m), 0.25)
    Rp = _inv_root_psd(opt.R + opt.eps * np.eye(n), 0.25)
    vals = []
    for i in range(task["V"].shape[1]):
        G = np.outer(task["U"][:, i], task["V"][:, i])
        vals.append(np.linalg.norm(Lp @ G @ Rp))
    return float(np.mean(vals))
