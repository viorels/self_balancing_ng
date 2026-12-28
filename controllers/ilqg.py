"""
iLQG as a polish on the predictive sampler (`mpc.sample_refine = 'ilqg'`).

The sampler (sampling_planner.py) finds the move; what it keeps is the
best of a few noisy plans, which is rough where the cost is nearly flat
(balancing on one wheel pair, cruising).  Here its winner is improved by
one step of iLQG and the result is kept only if its rollout scores lower
on the same cost: within a replan the planner is never worse than the
sampler alone.  Where the cost jumps (a wheel landing or lifting) the step
is simply not taken.

The problem iLQG sees is the sampler's own, piece by piece:

  stage     one feedback period (Servo.steps simulator steps);
  input     the Servo setpoints a = [u_ff, phi_ref] of the stage; the
            feedback law is part of the dynamics;
  state     the full MuJoCo state, in its tangent space (2 nv numbers);
  cost      DriveCost's state terms at the end of every stage (as
            residuals, Gauss-Newton), the torque term and the change of
            the torques from stage to stage.  The fall penalty is left
            out of the model: the rollout that decides is scored with all
            of it.

Derivatives of the simulator are MuJoCo's finite differences
(mjd_transitionFD), of the feedback law and of the residuals finite
differences in numpy.

RefinedSampler is PredictiveSampler with the plan held per stage instead
of as spline knots (the sampler's noise is still a spline, added on top),
and the iLQG step after each sampling round.
"""

from __future__ import annotations

import time

import mujoco
import numpy as np

from .sampling_planner import NU, PredictiveSampler

# Where the plan of a replan came from (telemetry `plan_src`).
SRC_KEPT, SRC_NOISE, SRC_FIXED, SRC_ILQG = 0, 1, 2, 3


def _qmul(a, b):
    """Quaternion product (w, x, y, z), over leading dimensions."""
    aw, ax, ay, az = (a[..., k] for k in range(4))
    bw, bx, by, bz = (b[..., k] for k in range(4))
    return np.stack([aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw], axis=-1)


class Tangent:
    """Full physics states to and from MuJoCo's tangent space (position
    differences as velocities: the free joint's rotation in the body
    frame), for a model whose first joint is free and whose others have
    one degree of freedom."""

    def __init__(self, pm):
        m = pm.model
        if m.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE or m.nq != m.nv + 1 \
                or m.na:
            raise ValueError('expected one free joint, then hinges')
        self.nv = m.nv
        self.nx = 2 * m.nv
        self.q0, self.v0 = 1, 1 + m.nq          # state: [time, qpos, qvel]

    def perturb(self, x, eps: float):
        """x (..., nstate) moved by eps along each tangent direction:
        (..., nx, nstate)."""
        nv, q0, v0 = self.nv, self.q0, self.v0
        X = np.repeat(np.asarray(x)[..., None, :], self.nx, axis=-2)
        for i in range(3):
            X[..., i, q0 + i] += eps
        quat = X[..., 3:6, q0 + 3:q0 + 7]
        dq = np.zeros((3, 4))
        dq[:, 0] = np.cos(0.5 * eps)
        dq[np.arange(3), 1 + np.arange(3)] = np.sin(0.5 * eps)
        X[..., 3:6, q0 + 3:q0 + 7] = _qmul(quat, dq)
        for i in range(6, nv):
            X[..., i, q0 + i + 1] += eps
        for i in range(nv):
            X[..., nv + i, v0 + i] += eps
        return X

    def diff(self, x, ref):
        """x - ref in the tangent space: (..., nx)."""
        nv, q0, v0 = self.nv, self.q0, self.v0
        x, ref = np.asarray(x), np.asarray(ref)
        out = np.empty(np.broadcast_shapes(x.shape, ref.shape)[:-1] + (self.nx,))
        out[..., :3] = x[..., q0:q0 + 3] - ref[..., q0:q0 + 3]
        conj = ref[..., q0 + 3:q0 + 7] * np.array([1.0, -1.0, -1.0, -1.0])
        dq = _qmul(conj, x[..., q0 + 3:q0 + 7])
        dq = np.where(dq[..., :1] < 0.0, -dq, dq)
        v = dq[..., 1:]
        nrm = np.linalg.norm(v, axis=-1, keepdims=True)
        ang = 2.0 * np.arctan2(nrm, dq[..., :1])
        out[..., 3:6] = np.where(nrm > 1e-12, v * ang / np.maximum(nrm, 1e-12),
                                 2.0 * v)
        out[..., 6:nv] = x[..., q0 + 7:v0] - ref[..., q0 + 7:v0]
        out[..., nv:] = x[..., v0:v0 + nv] - ref[..., v0:v0 + nv]
        return out


class ILQG:
    """One iLQG step on a plan of the sampler (see the module text)."""

    def __init__(self, sampler, config):
        m = config.mpc
        self.s = sampler
        self.pm = sampler.pm
        self.tan = Tangent(self.pm)
        self.eps = 1e-6
        self.steps = sampler.servo.steps
        self.S = sampler.n // self.steps
        # Levenberg-Marquardt term on the setpoints, in units of the
        # sampler's own noise: it adapts between replans.
        self.mu0 = float(m.sample_refine_mu)
        self.mu = self.mu0
        self.scale = 1.0 / np.array(m.sample_fb_noise, float) ** 2
        self.alphas = np.array(m.sample_refine_steps, float)
        self.last_ms = 0.0

    # ------------------------------------------------------------------
    # Linearisation
    # ------------------------------------------------------------------

    def _transitions(self, x, ctrl):
        """A (n, nx, nx) and B (n, nx, nu) of every simulator step from
        states x (n, nstate) under controls ctrl (n, nu)."""
        pm, nx = self.pm, self.tan.nx
        m = pm.model
        n = len(x)
        A = np.empty((n, nx, nx))
        B = np.empty((n, nx, m.nu))

        # One thread: in several the calls are short enough for the
        # threads to spend their time handing the interpreter over
        # (measured 2.5 times slower on 7 threads).
        d = self.s.datas[0]
        for i in range(n):
            mujoco.mj_setState(m, d, x[i], pm.spec)
            d.ctrl[:] = ctrl[i]
            mujoco.mjd_transitionFD(m, d, self.eps, 0, A[i], B[i], None, None)
        return A, B

    def linearise(self, state, a, states, u, cost):
        """
        The stage model along a rollout: setpoints a (S, NU), its states
        (n, nstate) and torques (n, NU) from `state`.

        Returns xb (S + 1, nstate) the states at the stage boundaries,
        up (S, NU) the torques before each stage, and for the state
        extended by those torques (nx + NU numbers): Fx (S, ., .),
        Fa (S, ., NU) the stage dynamics and the cost's derivatives
        lx (S + 1, .), lxx (S + 1, ., .), la (S, NU), laa (S, NU, NU),
        lax (S, NU, .).
        """
        pm, s, tan = self.pm, self.s, self.tan
        S, k, nx = self.S, self.steps, tan.nx
        n = S * k
        x = np.vstack([state[None], states[:n - 1]])       # before each step
        A, B = self._transitions(x, pm.controls(u[:n]))
        Bu = B @ pm.B                                      # per torque input
        xb = np.vstack([state[None], states[k - 1:n:k]])
        # The stage: the torques of the feedback law, held for k steps.
        Phi = np.broadcast_to(np.eye(nx), (S, nx, nx)).copy()
        G = np.zeros((S, nx, NU))
        for j in range(k):
            Aj, Bj = A[j::k], Bu[j::k]
            G = Aj @ G + Bj
            Phi = Aj @ Phi
        # The feedback law's derivatives.
        e = self.eps
        Xp = tan.perturb(xb, e)                            # (S+1, nx, nstate)
        u0 = s.servo.torques(xb[:-1], a)
        Sx = (s.servo.torques(Xp[:-1], a[:, None, :]) - u0[:, None, :]) / e
        Sx = Sx.transpose(0, 2, 1)                         # (S, NU, nx)
        ap = a[:, None, :] + e * np.eye(NU)
        Sa = (s.servo.torques(xb[:-1, None, :], ap) - u0[:, None, :]) / e
        Sa = Sa.transpose(0, 2, 1)                         # (S, NU, NU)
        Fx = Phi + G @ Sx
        Fa = G @ Sa
        # State cost at the end of every stage (Gauss-Newton on the
        # residuals), weighted as the rollout's score weights its steps.
        tau = np.arange(1, S + 1) * k * pm.dt
        r0 = cost.residuals(xb[1:], tau)                   # (S, R)
        J = (cost.residuals(Xp[1:], tau[:, None]) - r0[:, None, :]) / e
        J = J.transpose(0, 2, 1)                           # (S, R, nx)
        g = np.empty_like(r0)
        h = np.empty_like(r0)
        for i, (w, p) in enumerate(cost.norms()):
            ri = r0[:, i]
            if p is None:
                g[:, i], h[:, i] = 2.0 * w * ri, 2.0 * w
            else:
                q = np.sqrt(ri * ri + p * p)
                g[:, i], h[:, i] = w * ri / q, w * p * p / q ** 3
        wt = np.full(S, k / n)
        wt[-1] += cost.w_terminal
        lx = np.zeros((S + 1, nx))
        lxx = np.zeros((S + 1, nx, nx))
        lx[1:] = wt[:, None] * np.einsum('sr,srx->sx', g, J)
        lxx[1:] = wt[:, None, None] * np.einsum('sr,srx,sry->sxy', h, J, J)
        # Torque cost of the stage.
        W = (k / n) * cost.w_u
        Wu = 2.0 * W * u0                                  # (S, NU)
        la = np.einsum('su,sua->sa', Wu, Sa)
        lx[:-1] += np.einsum('su,sux->sx', Wu, Sx)
        WS = 2.0 * W[None, :, None]
        laa = np.einsum('sua,sub->sab', Sa, WS * Sa)
        lax = np.einsum('sua,sux->sax', Sa, WS * Sx)
        lxx[:-1] += np.einsum('sux,suy->sxy', Sx, WS * Sx)
        # The change of the torques from one stage to the next (and, if
        # the cost is told them, from the torques being applied): the
        # state is extended by the torques of the stage before.
        na = nx + NU
        up = np.vstack([u0[:1] if cost.u_prev is None else cost.u_prev[None],
                        u0[:-1]])                           # (S, NU)
        cd = cost.w_du / (pm.dt * n) * cost.w_u             # (NU,)
        rd = 2.0 * cd * (u0 - up)                           # gradients (S, NU)
        Wd = np.tile(2.0 * cd, (S, 1))                      # curvatures
        if cost.u_prev is None:
            rd[0], Wd[0] = 0.0, 0.0
        WD = Wd[:, :, None]
        fx = np.zeros((S, na, na))
        fx[:, :nx, :nx], fx[:, nx:, :nx] = Fx, Sx
        fa = np.concatenate([Fa, Sa], axis=1)
        gx = np.zeros((S + 1, na))
        gx[:, :nx] = lx
        gx[:-1, :nx] += np.einsum('su,sux->sx', rd, Sx)
        gx[:-1, nx:] = -rd
        hxx = np.zeros((S + 1, na, na))
        hxx[:, :nx, :nx] = lxx
        hxx[:-1, :nx, :nx] += np.einsum('sux,suy->sxy', Sx, WD * Sx)
        cross = -(WD * Sx)                                  # (S, NU, nx)
        hxx[:-1, nx:, :nx] = cross
        hxx[:-1, :nx, nx:] = cross.transpose(0, 2, 1)
        hxx[:-1, nx + np.arange(NU), nx + np.arange(NU)] = Wd
        ga = la + np.einsum('su,sua->sa', rd, Sa)
        haa = laa + np.einsum('sua,sub->sab', Sa, WD * Sa)
        hax = np.zeros((S, NU, na))
        hax[:, :, :nx] = lax + np.einsum('sua,sux->sax', Sa, WD * Sx)
        hax[:, :, nx:] = -(WD * Sa).transpose(0, 2, 1)
        return xb, up, fx, fa, gx, hxx, ga, haa, hax

    # ------------------------------------------------------------------
    # Backward pass
    # ------------------------------------------------------------------

    def backward(self, Fx, Fa, lx, lxx, la, laa, lax, mu: float):
        """Feed-forward k (S, NU) and gains K (S, NU, nx)."""
        S = len(Fx)
        kff = np.empty((S, NU))
        K = np.empty((S, NU, Fx.shape[-1]))
        Vx, Vxx = lx[S], lxx[S]
        reg = mu * np.diag(self.scale)
        for i in range(S - 1, -1, -1):
            fx, fa = Fx[i], Fa[i]
            Qx = lx[i] + fx.T @ Vx
            Qa = la[i] + fa.T @ Vx
            Qxx = lxx[i] + fx.T @ Vxx @ fx
            Qaa = laa[i] + fa.T @ Vxx @ fa + reg
            Qax = lax[i] + fa.T @ Vxx @ fx
            sol = np.linalg.solve(Qaa, np.column_stack([Qa, Qax]))
            kff[i], K[i] = -sol[:, 0], -sol[:, 1:]
            Vx = Qx + K[i].T @ Qaa @ kff[i] + K[i].T @ Qa + Qax.T @ kff[i]
            Vxx = Qxx + K[i].T @ Qaa @ K[i] + K[i].T @ Qax + Qax.T @ K[i]
            Vxx = 0.5 * (Vxx + Vxx.T)
        return kff, K

    # ------------------------------------------------------------------
    # One step
    # ------------------------------------------------------------------

    def step(self, state, a, states, u, cost):
        """
        Improve setpoints a (S, NU), whose rollout from `state` is
        (states, u).  Returns the candidates of the line search as
        (setpoints (L, S, NU), states, torques, costs), each rolled out
        with the gains and scored by `cost`.
        """
        tic = time.perf_counter()
        s, tan, k = self.s, self.tan, self.steps
        xb, up, Fx, Fa, lx, lxx, la, laa, lax = self.linearise(
            state, a, states, u, cost)
        kff, K = self.backward(Fx, Fa, lx, lxx, la, laa, lax, self.mu)
        # Each step size twice: with the gains, and open-loop (where the
        # horizon holds a change of support the gains can throw a rollout
        # far off; the feed-forward alone is then the safer half).
        al = np.concatenate([self.alphas, self.alphas])
        fb = np.repeat([1.0, 0.0], len(self.alphas))[:, None]

        def adjust(j, x, u_last):
            i = j // k
            dx = np.zeros((len(al), tan.nx + NU))
            dx[:, :tan.nx] = tan.diff(x, xb[i])
            if u_last is not None:
                dx[:, tan.nx:] = u_last - up[i]
            return al[:, None] * kff[i] + fb * (dx @ K[i].T)

        base = np.repeat(a[None], len(al), axis=0)
        st, uu, used = s.roll(state, np.repeat(base, k, axis=1), adjust)
        costs = cost(st, uu)
        self.last_ms = (time.perf_counter() - tic) * 1e3
        self.tried = al
        return used, st, uu, costs

    def adapt(self, alpha_taken):
        """Trust the model more after a full step, less after a short one
        or none."""
        if alpha_taken is None:
            self.mu = min(self.mu * 4.0, 1e4 * self.mu0)
        elif alpha_taken >= 0.99:
            self.mu = max(self.mu / 2.0, 1e-3 * self.mu0)
        elif alpha_taken < 0.5:
            self.mu = min(self.mu * 2.0, 1e4 * self.mu0)


class RefinedSampler(PredictiveSampler):
    """The predictive sampler with its plan held per feedback stage and an
    iLQG step after every sampling round (needs the feedback)."""

    def __init__(self, pm, config, seed=None, feedback=True):
        if not feedback:
            raise ValueError("sample_refine needs sample_feedback")
        super().__init__(pm, config, seed=seed, feedback=True)
        self.S = self.n // self.servo.steps
        self.ts = np.arange(self.S) * self.servo.period    # stage starts
        self.refine_iters = int(config.mpc.sample_refine_iters)
        self.margin = float(config.mpc.sample_refine_margin)
        self.ilqg = ILQG(self, config)
        self.reset()

    def reset(self):
        super().reset()
        if hasattr(self, 'S'):
            self.A = np.zeros((self.S, NU))     # the plan, a row per stage
            self.src = SRC_KEPT
            self.src_count = np.zeros(4, int)
            self.ilqg.mu = self.ilqg.mu0
            self.ilqg_ms = 0.0

    def get_state(self) -> dict:
        st = super().get_state()
        st.update(A=self.A.copy(), mu=self.ilqg.mu)
        return st

    def set_state(self, st: dict) -> None:
        super().set_state(st)
        self.A = st['A'].copy()
        self.ilqg.mu = st['mu']

    def action(self, t: float):
        i = int((t - self.t0) / self.servo.period + 1e-6)
        return self.A[min(max(i, 0), self.S - 1)]

    def _dense(self, P):
        """Spline knots (..., K, NU) at the stage starts (..., S, NU)."""
        return self._spline(P, self.ts)

    def _fixed_dense(self, state):
        """The fixed candidates of PredictiveSampler._fixed around the
        per-stage plan."""
        phi = float(self.pm.features(state)['phi'])
        out = [np.tile([0.0, phi], (self.S, 1))]
        for sgn in (-1.0, 1.0):
            turn = np.full((self.K, 1), sgn * self.hub_swing)
            turn[0], turn[1] = 0.0, -sgn * self.windup
            hub = phi + self._dense(turn)[:, 0]
            out.append(np.stack([self.A[:, 0], hub], axis=1))
        for sgn in (-1.0, 1.0):
            out.append(self.A + [sgn * 0.3 * self.u_max[0], 0.0])
        return np.array(out)

    def plan(self, t: float, state, cost, iterations: int = 1) -> float:
        tic = time.perf_counter()
        state = np.asarray(state, float)
        k = self.servo.steps
        if self.plans == 0:
            self.A[:, 1] = float(self.pm.features(state)['phi'])
        # Shift the plan by the stages gone by; the last one is held.
        gone = int(round((t - self.t0) / self.servo.period))
        if gone > 0:
            self.A = np.vstack([self.A[gone:],
                                np.repeat(self.A[-1:], min(gone, self.S), 0)])
        self.t0 = t
        ilqg_ms = 0.0
        for _ in range(iterations):
            noise = self.rng.standard_normal((self.N, self.K, NU)) \
                * (self.sigma * self.scale)
            if self.ladder is not None:
                noise *= self.ladder[:, None, None] * self.mask[:, None, :]
            else:
                noise[1::4] *= 2.0
            noise[0] = 0.0
            cand = self.A + self._dense(noise)
            n_fixed = 0
            if self.primitives and self.offer:
                fixed = self._fixed_dense(state)
                n_fixed = len(fixed)
                cand[1:1 + n_fixed] = fixed
            cand = np.clip(cand, -self.a_max, self.a_max)
            states, u = self.roll(state, np.repeat(cand, k, axis=1))
            costs = cost(states, u)
            best = int(np.argmin(costs))
            self.A = cand[best]
            self.best_cost = float(costs[best])
            self.src = (SRC_KEPT if best == 0 else
                        SRC_FIXED if best <= n_fixed else SRC_NOISE)
            xs, us = states[best], u[best]
            # The polish: a step of iLQG from the winner, kept if its
            # rollout is cheaper by more than the margin.
            if hasattr(cost, 'residuals'):
                for _ in range(self.refine_iters):
                    used, st, uu, cc = self.ilqg.step(state, self.A, xs, us,
                                                      cost)
                    ilqg_ms += self.ilqg.last_ms
                    j = int(np.argmin(cc))
                    if not cc[j] < self.best_cost - self.margin:
                        self.ilqg.adapt(None)
                        break
                    self.ilqg.adapt(float(self.ilqg.tried[j]))
                    self.A, xs, us = used[j], st[j], uu[j]
                    self.best_cost = float(cc[j])
                    self.src = SRC_ILQG
        self.src_count[self.src] += 1
        self.ilqg_ms = ilqg_ms
        self.last_ms = (time.perf_counter() - tic) * 1e3
        self.total_ms += self.last_ms
        self.plans += 1
        return self.best_cost
