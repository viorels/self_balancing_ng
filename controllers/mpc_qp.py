"""
Sparse linear-MPC quadratic programme for the tribot, solved with OSQP.

Decision vector (in this order):
    z_0 .. z_N        state trajectory        (NX each)
    u_0 .. u_{N-1}    input trajectory        (NU each)
    e_1 .. e_N        pitch-limit slack, >= 0 (scalar each)
    w_0 .. w_{N-1}    contact-row slack, >= 0 (scalar each)

Cost:
    sum_k  (z_k - zr_k)' Q_k (z_k - zr_k) + (u_k - ur_k)' R (u_k - ur_k)
         + (u_k - u_{k-1})' Rd (u_k - u_{k-1})
         + (z_N - zr_N)' P_N (z_N - zr_N)
         + sum_k  rho1 e_k + rho2 e_k^2  +  rho1c w_k + rho2c w_k^2

Constraints:
    z_0 = z_meas
    z_{k+1} = Ad_k z_k + Bd_k u_k + cd_k     (one model per stage, or one
                                              model for the whole horizon)
    u_min_k <= u_k <= u_max_k
    |theta_k| <= theta_max + e_k             (soft)
    |u_t,k + kappa u_d,k| <= tip_max         (4WD tipping; +inf otherwise)
    G_k z_k + H_k u_k + w_k >= g_k           (soft; n_rows rows per stage:
                                              contact forces, tread limits)
    e_k >= 0,  w_k >= 0

The per-stage models make the prediction time-varying: the controller
linearises along its previous plan (or the step planner's reference), so
a leg that sweeps through tens of degrees within the horizon, or a
contact that changes inside it, is represented stage by stage.

The sparsity pattern is fixed at construction so that every subsequent
solve only updates the numeric values (OSQP `update`), which keeps the
per-tick cost to a warm-started solve.
"""

from __future__ import annotations

import time

import numpy as np
import osqp
import scipy.sparse as sp

from .mpc_plant import NX, NU


class MPCQP:
    """Builds and re-solves the MPC QP with a fixed sparsity pattern."""

    THETA_IDX = 2      # index of theta in the state vector

    def __init__(self, N: int, Q: np.ndarray, R: np.ndarray, Rd: np.ndarray,
                 theta_max: float, rho1: float, rho2: float,
                 max_iter: int = 400, eps: float = 1e-4,
                 n_rows: int = 4, rho1c: float = 50.0, rho2c: float = 50.0):
        self.N = N
        self.R = np.asarray(R, dtype=float)
        self.Rd = np.asarray(Rd, dtype=float)
        self.theta_max = theta_max
        self.rho1 = rho1
        self.rho2 = rho2
        self.n_rows = n_rows
        self.rho1c = rho1c
        self.rho2c = rho2c

        n_z = NX * (N + 1)
        n_u = NU * N
        self.n_z, self.n_u = n_z, n_u
        self.n = n_z + n_u + N + N
        self.iz = lambda k: NX * k
        self.iu = lambda k: n_z + NU * k
        self.ie = lambda k: n_z + n_u + (k - 1)
        self.iw = lambda k: n_z + n_u + N + k

        # Constraint row offsets
        self.r_init = 0
        self.r_dyn = NX
        self.r_ubox = self.r_dyn + NX * N
        self.r_pitch = self.r_ubox + NU * N
        self.r_tip = self.r_pitch + 2 * N
        self.r_slack = self.r_tip + N
        self.r_rows = self.r_slack + N
        self.r_wslack = self.r_rows + n_rows * N
        self.m = self.r_wslack + N

        self._tri = np.triu_indices(NX)
        self._tri_u = np.triu_indices(NU)
        self._build_pattern()
        self._Qk = np.tile(np.asarray(Q, dtype=float), (N, 1, 1))
        self._P_terminal = np.zeros((NX, NX))
        self._Pval = self._cost_values()
        self._q = np.zeros(self.n)
        self._l = np.zeros(self.m)
        self._u = np.zeros(self.m)

        # Constant bounds
        self._l[self.r_slack:self.r_slack + N] = 0.0
        self._u[self.r_slack:self.r_slack + N] = np.inf
        self._l[self.r_wslack:self.r_wslack + N] = 0.0
        self._u[self.r_wslack:self.r_wslack + N] = np.inf
        self._u[self.r_rows:self.r_rows + n_rows * N] = np.inf
        self._no_rows = (np.zeros((N, n_rows, NX)), np.zeros((N, n_rows, NU)),
                         np.full((N, n_rows), -np.inf))

        # Placeholder model to set up the solver
        Ad = np.tile(np.eye(NX), (N, 1, 1))
        Bd = np.zeros((N, NX, NU))
        self._Aval = self._constraint_values(Ad, Bd, 0.0, self._no_rows[0],
                                             self._no_rows[1])
        self._fill_bounds(np.zeros(NX), np.zeros((N, NX)),
                          np.full((N, NU), -1.0), np.full((N, NU), 1.0),
                          np.inf, self._no_rows[2])

        self.prob = osqp.OSQP()
        self.prob.setup(P=self._P_csc(self._Pval), q=self._q,
                        A=self._A_csc(self._Aval), l=self._l, u=self._u,
                        verbose=False, warm_starting=True,
                        max_iter=max_iter, eps_abs=eps, eps_rel=eps,
                        polishing=False, adaptive_rho=True,
                        check_termination=10)

        self.last_solve_ms = 0.0
        self.last_status = ''
        self.last_iter = 0
        self.solve_count = 0
        self.fail_count = 0
        self.last_row_slack = 0.0
        self._x_prev = None

    @property
    def Q(self):
        """State weight of the first stage (all stages unless set per stage)."""
        return self._Qk[0]

    # ------------------------------------------------------------------
    # Sparsity patterns
    # ------------------------------------------------------------------

    def _build_pattern(self):
        """Enumerate every structural entry of P and A once."""
        N, nc = self.N, self.n_rows
        # --- Cost matrix P (upper triangle only) ---
        rows, cols = [], []
        for k in range(N + 1):
            base = self.iz(k)
            for i in range(NX):
                for j in range(i, NX):
                    rows.append(base + i)
                    cols.append(base + j)
        for k in range(N):
            base = self.iu(k)
            for i in range(NU):
                for j in range(i, NU):
                    rows.append(base + i)
                    cols.append(base + j)
        for k in range(1, N):
            b0, b1 = self.iu(k - 1), self.iu(k)
            for i in range(NU):
                for j in range(NU):
                    rows.append(b0 + i)
                    cols.append(b1 + j)
        for k in range(1, N + 1):
            rows.append(self.ie(k))
            cols.append(self.ie(k))
        for k in range(N):
            rows.append(self.iw(k))
            cols.append(self.iw(k))
        self._P_rows = np.array(rows)
        self._P_cols = np.array(cols)
        self._P_perm = self._csc_permutation(self._P_rows, self._P_cols,
                                             (self.n, self.n))

        # --- Constraint matrix A ---
        rows, cols = [], []
        # z_0 = z_meas
        for i in range(NX):
            rows.append(self.r_init + i)
            cols.append(self.iz(0) + i)
        # dynamics: -Ad z_k - Bd u_k + z_{k+1} = cd
        for k in range(N):
            r0 = self.r_dyn + NX * k
            for i in range(NX):
                for j in range(NX):
                    rows.append(r0 + i)
                    cols.append(self.iz(k) + j)
                for j in range(NU):
                    rows.append(r0 + i)
                    cols.append(self.iu(k) + j)
                rows.append(r0 + i)
                cols.append(self.iz(k + 1) + i)
        # input box
        for k in range(N):
            for j in range(NU):
                rows.append(self.r_ubox + NU * k + j)
                cols.append(self.iu(k) + j)
        # pitch soft limit: theta_k - e_k <= theta_max ; theta_k + e_k >= -theta_max
        for k in range(1, N + 1):
            r = self.r_pitch + 2 * (k - 1)
            rows += [r, r, r + 1, r + 1]
            cols += [self.iz(k) + self.THETA_IDX, self.ie(k),
                     self.iz(k) + self.THETA_IDX, self.ie(k)]
        # tipping: u_t + kappa u_d
        for k in range(N):
            r = self.r_tip + k
            rows += [r, r]
            cols += [self.iu(k) + 0, self.iu(k) + 1]
        # slack >= 0
        for k in range(1, N + 1):
            rows.append(self.r_slack + (k - 1))
            cols.append(self.ie(k))
        # contact rows: G z_k + H u_k + w_k >= g
        for k in range(N):
            for c in range(nc):
                r = self.r_rows + nc * k + c
                for j in range(NX):
                    rows.append(r)
                    cols.append(self.iz(k) + j)
                for j in range(NU):
                    rows.append(r)
                    cols.append(self.iu(k) + j)
                rows.append(r)
                cols.append(self.iw(k))
        # row slack >= 0
        for k in range(N):
            rows.append(self.r_wslack + k)
            cols.append(self.iw(k))
        self._A_rows = np.array(rows)
        self._A_cols = np.array(cols)
        self._A_perm = self._csc_permutation(self._A_rows, self._A_cols,
                                             (self.m, self.n))

    @staticmethod
    def _csc_permutation(rows, cols, shape):
        """Permutation from entry order to CSC data order (no duplicates)."""
        idx = np.arange(len(rows), dtype=float) + 1.0
        M = sp.coo_matrix((idx, (rows, cols)), shape=shape).tocsc()
        return (M.data - 1.0).astype(int)

    def _P_csc(self, vals):
        return sp.csc_matrix((vals[self._P_perm],
                              (self._P_rows[self._P_perm],
                               self._P_cols[self._P_perm])),
                             shape=(self.n, self.n))

    def _A_csc(self, vals):
        return sp.csc_matrix((vals[self._A_perm],
                              (self._A_rows[self._A_perm],
                               self._A_cols[self._A_perm])),
                             shape=(self.m, self.n))

    # ------------------------------------------------------------------
    # Numeric values (same entry order as _build_pattern)
    # ------------------------------------------------------------------

    def _cost_values(self):
        """Values of the upper-triangular P (OSQP form 1/2 x'Px)."""
        N = self.N
        W = np.concatenate([self._Qk, self._P_terminal[None]], axis=0)
        v_z = 2.0 * W[:, self._tri[0], self._tri[1]].ravel()
        Wu = np.tile(self.R, (N, 1, 1))
        if N > 1:
            Wu[0] += self.Rd
            Wu[-1] += self.Rd
            Wu[1:-1] += 2.0 * self.Rd
        v_u = 2.0 * Wu[:, self._tri_u[0], self._tri_u[1]].ravel()
        v_x = np.tile(-2.0 * self.Rd.ravel(), max(N - 1, 0))
        return np.concatenate([v_z, v_u, v_x,
                               np.full(N, 2.0 * self.rho2),
                               np.full(N, 2.0 * self.rho2c)])

    def _constraint_values(self, Ad, Bd, kappa, G, H):
        N, nc = self.N, self.n_rows
        dyn = np.concatenate([-Ad, -Bd, np.ones((N, NX, 1))], axis=2).ravel()
        pitch = np.tile([1.0, -1.0, 1.0, 1.0], N)
        tip = np.tile([kappa, 1.0], N)
        rws = np.concatenate([G, H, np.ones((N, nc, 1))], axis=2).ravel()
        return np.concatenate([np.ones(NX), dyn, np.ones(NU * N), pitch, tip,
                               np.ones(N), rws, np.ones(N)])

    def _fill_bounds(self, z0, cd, u_min, u_max, tip_max, g):
        N = self.N
        l, u = self._l, self._u
        l[self.r_init:self.r_init + NX] = z0
        u[self.r_init:self.r_init + NX] = z0
        l[self.r_dyn:self.r_dyn + NX * N] = cd.ravel()
        u[self.r_dyn:self.r_dyn + NX * N] = cd.ravel()
        l[self.r_ubox:self.r_ubox + NU * N] = u_min.ravel()
        u[self.r_ubox:self.r_ubox + NU * N] = u_max.ravel()
        l[self.r_pitch:self.r_pitch + 2 * N:2] = -np.inf
        u[self.r_pitch:self.r_pitch + 2 * N:2] = self.theta_max
        l[self.r_pitch + 1:self.r_pitch + 2 * N:2] = -self.theta_max
        u[self.r_pitch + 1:self.r_pitch + 2 * N:2] = np.inf
        l[self.r_tip:self.r_tip + N] = -tip_max
        u[self.r_tip:self.r_tip + N] = tip_max
        l[self.r_rows:self.r_rows + self.n_rows * N] = g.ravel()

    def _fill_linear(self, z_ref, u_ref):
        """Linear cost term q from references."""
        N = self.N
        q = self._q
        q[:] = 0.0
        W = np.concatenate([self._Qk, self._P_terminal[None]], axis=0)
        q[:self.n_z] = -2.0 * np.einsum('kij,kj->ki', W, z_ref).ravel()
        q[self.n_z:self.n_z + self.n_u] = -2.0 * (u_ref @ self.R.T).ravel()
        q[self.ie(1):self.ie(1) + N] = self.rho1
        q[self.iw(0):self.iw(0) + N] = self.rho1c

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_weights(self, Q: np.ndarray, P_terminal: np.ndarray):
        """
        Update the state weights and terminal cost (same sparsity).
        Q is (NX, NX) for every stage, or (N, NX, NX) per stage.
        """
        Q = np.asarray(Q, dtype=float)
        self._Qk = Q.copy() if Q.ndim == 3 else np.tile(Q, (self.N, 1, 1))
        self._P_terminal = np.asarray(P_terminal, dtype=float)
        self._Pval = self._cost_values()
        self.prob.update(Px=self._Pval[self._P_perm])

    def solve(self, z0, Ad, Bd, cd, z_ref, u_ref, u_min, u_max,
              kappa=0.0, tip_max=np.inf, rows=None):
        """
        Solve for the current state and model.

        Ad, Bd, cd: one model (NX, NX), (NX, NU), (NX,) for every stage, or
                    per-stage arrays (N, NX, NX), (N, NX, NU), (N, NX).
        z_ref:      (N+1, NX) state references.
        u_ref, u_min, u_max: (NU,) or per stage (N, NU).
        rows:       optional (G (N, n, NX), H (N, n, NU), g (N, n)), n <=
                    n_rows, soft constraints G_k z_k + H_k u_k >= g_k.
        Returns (u_traj (N, NU), z_traj (N+1, NX), ok).
        """
        N = self.N
        Ad, Bd, cd = np.asarray(Ad), np.asarray(Bd), np.asarray(cd)
        if Ad.ndim == 2:
            Ad = np.broadcast_to(Ad, (N, NX, NX))
            Bd = np.broadcast_to(Bd, (N, NX, NU))
            cd = np.broadcast_to(cd, (N, NX))
        u_ref = np.broadcast_to(np.asarray(u_ref, float), (N, NU))
        u_min = np.broadcast_to(np.asarray(u_min, float), (N, NU))
        u_max = np.broadcast_to(np.asarray(u_max, float), (N, NU))
        if rows is None:
            G, H, g = self._no_rows
        else:
            G, H, g = (a.copy() for a in self._no_rows)
            n = rows[0].shape[1]
            G[:, :n], H[:, :n], g[:, :n] = rows

        self._Aval = self._constraint_values(Ad, Bd, kappa, G, H)
        self._fill_bounds(z0, cd, u_min, u_max, tip_max, g)
        self._fill_linear(np.asarray(z_ref, float), u_ref)
        self.prob.update(q=self._q, l=self._l, u=self._u,
                         Ax=self._Aval[self._A_perm])

        t0 = time.perf_counter()
        res = self.prob.solve()
        self.last_solve_ms = (time.perf_counter() - t0) * 1e3
        self.last_status = res.info.status
        self.last_iter = int(res.info.iter)
        self.solve_count += 1

        ok = res.info.status_val in (1, 2)   # solved / solved inaccurate
        x = res.x
        if not ok or x is None or not np.all(np.isfinite(x)):
            self.fail_count += 1
            if self._x_prev is None:
                return None, None, False
            x = self._x_prev
            ok = False
        else:
            self._x_prev = x.copy()

        z_traj = x[:self.n_z].reshape(N + 1, NX)
        u_traj = x[self.n_z:self.n_z + self.n_u].reshape(N, NU)
        self.last_row_slack = float(x[self.iw(0):self.iw(0) + N].max())
        return u_traj, z_traj, ok
