"""
Terrain-aware planar model of the tribot with explicit wheel contacts.

One symbolic model (CasADi) serves the step planner and the tracking MPC.
It extends controllers/mpc_plant.py, which knows two flat-ground modes, to
any set of wheel-terrain contacts: a wheel rolling on a tread or a ramp, a
wheel jammed in the corner under a riser, and two wheels of the cluster on
two surfaces.

Floating-base coordinates (forward f, up z; conventions of mpc_plant.py):

    q = [x, z, psi, theta, W]

    x, z    hub axis position
    psi     absolute cluster rotation, bottom-wheel-forward positive
            (hub joint phi = psi + theta)
    theta   body pitch, forward-lean positive
    W       absolute wheel spin, forward-rolling positive; the three
            wheels of a side are belt coupled, so one angle serves all
            (wheel joint = -W - psi)

Wheel i (0 = front-lower in the 4WD pose, 1 = top, 2 = rear-lower) sits at
angle a_i = psi + 60 deg + i * 120 deg from straight-down, forward positive.

Inputs u = [u_d, u_t] (both sides summed).  By the free-hub trick the drive
torque acts on W and reacts on the body (+u_d on W, -u_d on theta, nothing
on the cluster); the hub torque acts on the hub joint (+u_t on psi and on
theta).

Terrain is a polyline of straight segments.  A segment has a start point
and an inclination beta: tangent t = (cos beta, sin beta), outward normal
n = (-sin beta, cos beta).  A level tread has beta = 0, a ramp 0 < beta,
a riser faced from below beta = +90 deg (t points up, n back at the robot).

Contact modes (the `kind` of a mode), with the minimal state they leave
free in the tracking layout z = [s, s_dot, theta, theta_dot, lam, lam_dot]:

    'S'   wheel i rolls on a segment               free: s, theta, lam
    'D'   wheel i rolls, wheel j bears on a        free: s, theta
          parallel segment (4WD, oblique stance)
    'P'   wheel i jammed in a corner (pinned)      free: theta, lam
    'PD'  wheel i pinned, wheel j bears on a       free: theta
          segment (double support at a riser)

    s    position of the primary wheel centre along its segment (m)
    lam  leg angle of the primary wheel: direction wheel centre -> hub
         from the vertical, hub-forward positive (lam = -a_i)

Locked coordinates keep their value: their rows of the dynamics are zero,
as the leg rows of the 4WD model in mpc_plant.py.

Contact forces come out of the same model as multipliers of the contact
constraints, so friction and lift-off limits are plain functions of state
and input:

    'S'   [N, T]              normal, tangential (along t) on the wheel
    'D'   [N1, T1, N2]        the second wheel carries no tangential force
                              in the model (see note below)
    'P'   [Fx, Fz, tauW]      resultant on the pinned wheel centre and the
                              friction moment that stops its spin
    'PD'  [Fx, Fz, tauW, N2]

Note on 'D': with belt-coupled wheels both rolling constraints coincide on
parallel surfaces, so the split of the tangential force between the two
wheels is undetermined; the model books all of it on the primary wheel.
Use T1 against mu * (N1 + N2).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import casadi as ca
import numpy as np

from .mpc_plant import NX, NU, PlantParams

_PI_3 = math.pi / 3.0
_2PI_3 = 2.0 * math.pi / 3.0

# Angle of wheel i from straight-down (forward positive) at psi = 0.
WHEEL_OFFSET = (_PI_3, math.pi, 5.0 * _PI_3)

# Indices of (s, theta, lam) left free by each mode kind.
FREE = {'S': (0, 1, 2), 'D': (0, 1), 'P': (1, 2), 'PD': (1,)}
FORCE_NAMES = {'S': ('N', 'T'), 'D': ('N1', 'T1', 'N2'),
               'P': ('Fx', 'Fz', 'tauW'), 'PD': ('Fx', 'Fz', 'tauW', 'N2')}


@dataclass(frozen=True)
class Segment:
    """Straight piece of ground: start point and inclination."""
    x0: float
    z0: float
    beta: float = 0.0
    length: float = float('inf')

    @property
    def t(self):
        return np.array([math.cos(self.beta), math.sin(self.beta)])

    @property
    def n(self):
        return np.array([-math.sin(self.beta), math.cos(self.beta)])

    @property
    def params(self):
        return [self.x0, self.z0, self.beta]

    def wheel_centre(self, s: float, r: float) -> np.ndarray:
        """Centre of a wheel of radius r resting on the segment at s."""
        return np.array([self.x0, self.z0]) + s * self.t + r * self.n


def segments_from_profile(vertices):
    """Polyline [(d, z), ...] (see terrain.terrain_profile) -> [Segment]."""
    segs = []
    for (d0, z0), (d1, z1) in zip(vertices[:-1], vertices[1:]):
        length = math.hypot(d1 - d0, z1 - z0)
        if length < 1e-9:
            continue
        segs.append(Segment(d0, z0, math.atan2(z1 - z0, d1 - d0), length))
    return segs


class Mode:
    """One contact mode: compiled dynamics, linearisation and forces."""

    def __init__(self, plant, kind, i, j, n_par, f, lin, forces, kin):
        self.plant = plant        # for the current body-mass scale
        self.kind = kind
        self.i = i
        self.j = j
        self.n_par = n_par
        self.free = FREE[kind]
        self.force_names = FORCE_NAMES[kind]
        # CasADi functions (also used symbolically by the step planner)
        # The last argument, kappa, scales the body mass and inertia.
        self.F_f = f              # (z, u, p, kappa) -> z_dot
        self.F_lin = lin          # (z, u, p, kappa) -> A, B, z_dot
        self.F_forces = forces    # (z, u, p, kappa) -> contact forces
        self.F_kin = kin          # (z, p)           -> q, v (floating base)
        # One dense column [vec(A); vec(B); z_dot] per point, for fast
        # batched evaluation (N -> mapped function).
        zs, us, ps, ks = (ca.SX.sym('z', NX), ca.SX.sym('u', NU),
                          ca.SX.sym('p', n_par), ca.SX.sym('kappa'))
        A_, B_, f_ = lin(zs, us, ps, ks)
        F_ = forces(zs, us, ps, ks)
        self.n_forces = int(F_.shape[0])
        self._packed = ca.Function('packed', [zs, us, ps, ks], [ca.densify(
            ca.vertcat(ca.vec(A_), ca.vec(B_), f_,
                       ca.vec(ca.jacobian(F_, zs)), ca.vec(ca.jacobian(F_, us)),
                       F_))])
        self._mapped = {}

    @property
    def locked(self):
        return tuple(k for k in range(3) if k not in self.free)

    def f(self, z, u, p):
        return np.array(self.F_f(z, u, p, self.plant.kappa)).ravel()

    def forces(self, z, u, p):
        return np.array(self.F_forces(z, u, p, self.plant.kappa)).ravel()

    def kin(self, z, p):
        q, v = self.F_kin(z, p)
        return np.array(q).ravel(), np.array(v).ravel()

    def lin(self, z, u, p):
        """Exact linearisation z_dot ~= A z + B u + c about (z, u)."""
        A, B, f0 = self.F_lin(z, u, p, self.plant.kappa)
        A, B = np.array(A), np.array(B)
        f0 = np.array(f0).ravel()
        c = f0 - A @ np.asarray(z, float) - B @ np.asarray(u, float)
        return A, B, c

    # ------------------------------------------------------------------
    # Along a trajectory (the MPC's prediction steps)
    # ------------------------------------------------------------------

    def lin_traj(self, Z, U, p, forces=False):
        """
        Continuous-time linearisation at N points in one call.

        Z (N, NX), U (N, NU): the points; p: the mode parameters (one set,
        or (N, n_par) per point).  Returns A (N, NX, NX), B (N, NX, NU),
        c (N, NX) with z_dot ~= A_k z + B_k u + c_k, exact at (Z_k, U_k).

        With `forces`, also returns the contact forces linearised at the
        same points: Fz (N, nf, NX), Fu (N, nf, NU), F0 (N, nf) with
        forces ~= Fz_k z + Fu_k u + F0_k.
        """
        Z = np.atleast_2d(np.asarray(Z, float))
        U = np.atleast_2d(np.asarray(U, float))
        N = Z.shape[0]
        Pm = np.asarray(p, float)
        if Pm.ndim == 1:
            Pm = np.tile(Pm, (N, 1))
        if N not in self._mapped:
            self._mapped[N] = self._packed.map(N) if N > 1 else self._packed
        kap = np.full((1, N), self.plant.kappa)
        out = self._mapped[N](Z.T, U.T, Pm.T, kap).full()      # (84, N)
        nA, nB = NX * NX, NX * NU
        A = out[:nA].T.reshape(N, NX, NX).transpose(0, 2, 1)   # vec() is column-major
        B = out[nA:nA + nB].T.reshape(N, NU, NX).transpose(0, 2, 1)
        o = nA + nB
        F0 = out[o:o + NX].T
        c = F0 - np.einsum('kij,kj->ki', A, Z) - np.einsum('kij,kj->ki', B, U)
        if not forces:
            return A, B, c
        o += NX
        nf = self.n_forces
        Fz = out[o:o + nf * NX].T.reshape(N, NX, nf).transpose(0, 2, 1)
        o += nf * NX
        Fu = out[o:o + nf * NU].T.reshape(N, NU, nf).transpose(0, 2, 1)
        o += nf * NU
        Fv = out[o:o + nf].T
        Fc = Fv - np.einsum('kij,kj->ki', Fz, Z) - np.einsum('kij,kj->ki', Fu, U)
        return A, B, c, Fz, Fu, Fc

    def lin_discrete(self, Z, U, p, dt):
        """
        Discrete-time linearisation along a trajectory (zero-order hold):
            z_{k+1} ~= Ad_k z_k + Bd_k u_k + cd_k
        Returns Ad (N, NX, NX), Bd (N, NX, NU), cd (N, NX).
        """
        return discretize_batch(*self.lin_traj(Z, U, p)[:3], dt)

    def step(self, z, u, p, dt, substeps=2):
        """Nonlinear prediction: state after dt under constant input (RK4)."""
        z = np.asarray(z, float)
        h = dt / substeps
        for _ in range(substeps):
            k1 = self.f(z, u, p)
            k2 = self.f(z + 0.5 * h * k1, u, p)
            k3 = self.f(z + 0.5 * h * k2, u, p)
            k4 = self.f(z + h * k3, u, p)
            z = z + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        return z

    # ------------------------------------------------------------------
    # Equilibrium
    # ------------------------------------------------------------------

    def trim(self, p, theta=None, s=0.0, lam_guess=0.0, lam=None,
             theta_guess=0.0):
        """
        Stationary point of the mode: every acceleration zero.

        Give the body pitch `theta` to get the leg angle (where the mode
        leaves it free) and the input that hold it; on a slope that input
        is the gravity feedforward.  Or give the leg angle `lam` (mode
        'S') to get the body pitch that puts the centre of mass over the
        contact, and the input.  Returns (z_eq, u_eq).
        """
        solve_theta = theta is None
        z = np.array([s, 0.0, theta_guess if solve_theta else theta, 0.0,
                      lam if lam is not None else lam_guess, 0.0])
        u = np.zeros(NU)
        acc_rows = [2 * k + 1 for k in self.free]
        lam_free = 2 in self.free and lam is None
        for _ in range(40):
            A, B, f0 = self.F_lin(z, u, p, self.plant.kappa)
            A, B = np.array(A), np.array(B)
            f0 = np.array(f0).ravel()[acc_rows]
            if np.abs(f0).max() < 1e-10:
                break
            # Unknowns: one angle (where free) and the two inputs.
            cols = []
            if solve_theta:
                cols.append(A[acc_rows, 2][:, None])
            elif lam_free:
                cols.append(A[acc_rows, 4][:, None])
            Jm = np.hstack(cols + [B[acc_rows, :]])
            step, *_ = np.linalg.lstsq(Jm, -f0, rcond=None)
            if cols:
                z[2 if solve_theta else 4] += float(np.clip(step[0], -0.3, 0.3))
                u += step[1:]
            else:
                u += step
        return z, u


class HybridPlant:
    """Planar tribot on piecewise-straight terrain, any contact mode."""

    def __init__(self, params: PlantParams):
        self.p = params
        # Scale on the body mass and inertia that every mode's functions
        # are evaluated with (1 = as configured).  Set from an online
        # estimate with set_body_scale(); results cached by callers must
        # be dropped when it changes.
        self.kappa = 1.0
        self._modes = {}
        self._build_floating_base()

    # ------------------------------------------------------------------
    # Floating-base model
    # ------------------------------------------------------------------

    def _wheel_centre(self, q, i):
        a = q[2] + WHEEL_OFFSET[i]
        return ca.vertcat(q[0] + self.p.R * ca.sin(a), q[1] - self.p.R * ca.cos(a))

    def set_body_scale(self, kappa: float):
        self.kappa = float(kappa)

    def _energies(self, q, v, kappa):
        """Kinetic and potential energy for symbolic floating-base (q, v),
        with the body mass and inertia scaled by kappa."""
        p = self.p
        hub = ca.vertcat(q[0], q[1])
        body = ca.vertcat(q[0] + p.l_cog * ca.sin(q[3]),
                          q[1] + p.l_cog * ca.cos(q[3]))
        points = [(p.m_hub, hub), (kappa * p.m_body, body)]
        points += [(2.0 * p.m_wheel, self._wheel_centre(q, i)) for i in range(3)]
        T = 0.0
        V = 0.0
        for m, pos in points:
            vel = ca.jtimes(pos, q, v)
            T += 0.5 * m * ca.dot(vel, vel)
            V += m * p.g * pos[1]
        T += 0.5 * p.I_hub * v[2] ** 2
        T += 0.5 * kappa * p.I_body * v[3] ** 2
        T += 0.5 * p.n_wheels * p.I_wheel * v[4] ** 2
        return T, V

    def _applied(self, v, u):
        """Generalised forces of the motors and the hub joint damping."""
        damp = self.p.c_hub * (v[2] + v[3])        # hub joint rate
        return ca.vertcat(0.0, 0.0, u[1] - damp, -u[0] + u[1] - damp, u[0])

    def _build_floating_base(self):
        q = ca.SX.sym('q', 5)
        v = ca.SX.sym('v', 5)
        kap = ca.SX.sym('kappa')
        T, V = self._energies(q, v, kap)
        mom = ca.gradient(T, v)
        M = ca.jacobian(mom, v)
        bias = ca.jtimes(mom, q, v) - ca.gradient(T, q) + ca.gradient(V, q)
        self._fb = ca.Function('fb', [q, v, kap], [M, bias])
        self._TV = ca.Function('TV', [q, v, kap], [T, V])
        self._jc = [ca.Function(f'jc{i}', [q],
                                [ca.jacobian(self._wheel_centre(q, i), q)])
                    for i in range(3)]
        self._wc = ca.Function('wc', [q], [ca.horzcat(
            *[self._wheel_centre(q, i) for i in range(3)])])

    def wheel_centres(self, q):
        """3 wheel centres (columns) for floating-base q."""
        return np.array(self._wc(q))

    def mass_matrix(self, q):
        M, _ = self._fb(q, np.zeros(5), self.kappa)
        return np.array(M)

    # ------------------------------------------------------------------
    # Contact modes
    # ------------------------------------------------------------------

    def mode(self, kind: str, i: int, j: int | None = None) -> Mode:
        """Contact mode `kind` with primary wheel i (and second wheel j)."""
        key = (kind, i, j)
        if key not in self._modes:
            self._modes[key] = self._build_mode(kind, i, j)
        return self._modes[key]

    def _build_mode(self, kind, i, j):
        if kind not in FREE:
            raise ValueError(f"unknown mode kind '{kind}'")
        if (kind in ('D', 'PD')) != (j is not None):
            raise ValueError("modes 'D' and 'PD' need a second wheel j")
        P = self.p
        z = ca.SX.sym('z', NX)
        u = ca.SX.sym('u', NU)
        rolling = kind in ('S', 'D')
        n_par = (3 if rolling else 2) + (3 if j is not None else 0)
        par = ca.SX.sym('p', n_par)
        kap = ca.SX.sym('kappa')

        s, th, lam = z[0], z[2], z[4]
        coords = [z[0], z[2], z[4]]
        rates = [z[1], z[3], z[5]]
        free = FREE[kind]
        y = ca.vertcat(*[coords[k] for k in free])
        yd = ca.vertcat(*[rates[k] for k in free])

        # --- Embedding q(y): primary wheel centre -> hub -> cluster ---
        if rolling:
            b = par[2]
            t1 = ca.vertcat(ca.cos(b), ca.sin(b))
            n1 = ca.vertcat(-ca.sin(b), ca.cos(b))
            c = ca.vertcat(par[0], par[1]) + s * t1 + P.r * n1
            W = s / P.r
            second = par[3:6] if j is not None else None
        else:
            c = ca.vertcat(par[0], par[1])
            W = 0.0
            second = par[2:5] if j is not None else None
        hub = c + P.R * ca.vertcat(ca.sin(lam), ca.cos(lam))
        psi = -lam - WHEEL_OFFSET[i]
        q = ca.vertcat(hub, psi, th, W)
        G = ca.jacobian(q, y)
        v = G @ yd

        # --- Minimal-coordinate Lagrangian dynamics ---
        T, V = self._TV(q, v, kap)
        mom = ca.gradient(T, yd)
        My = ca.jacobian(mom, yd)
        bias = ca.jtimes(mom, y, yd) - ca.gradient(T, y) + ca.gradient(V, y)
        Qq = self._applied(v, u)
        ydd = ca.solve(My, G.T @ Qq - bias)

        zdot = [0.0] * NX
        for n, k in enumerate(free):
            zdot[2 * k] = rates[k]
            zdot[2 * k + 1] = ydd[n]
        zdot = ca.vertcat(*zdot)

        # --- Contact forces from the floating-base residual ---
        qdd = ca.jtimes(v, y, yd) + G @ ydd
        Mq, hq = self._fb(q, v, kap)
        res = Mq @ qdd + hq - Qq
        Jc_i = self._jc[i](q)
        e_w = ca.DM([[0, 0, 0, 0, 1]])
        if rolling:
            rows = [n1.T @ Jc_i, t1.T @ Jc_i - P.r * e_w]
        else:
            rows = [Jc_i[0, :], Jc_i[1, :], e_w]
        if j is not None:
            n2 = ca.vertcat(-ca.sin(second[2]), ca.cos(second[2]))
            rows.append(n2.T @ self._jc[j](q))
        J = ca.vertcat(*rows)
        forces = ca.solve(J @ J.T, J @ res)

        # --- Exact Jacobians, locked columns removed ---
        A = ca.jacobian(zdot, z)
        B = ca.jacobian(zdot, u)
        mask = np.zeros((NX, NX))
        for k in free:
            mask[:, 2 * k] = 1.0
            mask[:, 2 * k + 1] = 1.0
        A = A * ca.DM(mask)

        name = f"{kind}{i}{'' if j is None else j}"
        return Mode(
            self, kind, i, j, n_par,
            ca.Function(f'f_{name}', [z, u, par, kap], [zdot]),
            ca.Function(f'lin_{name}', [z, u, par, kap],
                        [ca.densify(A), ca.densify(B), zdot]),
            ca.Function(f'forces_{name}', [z, u, par, kap], [forces]),
            ca.Function(f'kin_{name}', [z, par], [q, v]),
        )

    # ------------------------------------------------------------------
    # Geometry helpers
    # ------------------------------------------------------------------

    def leg_angle_double(self, i, j, seg_i: Segment, seg_j: Segment,
                         lam_guess: float) -> float:
        """
        Leg angle of wheel i at which wheel j also rests on its segment,
        for two parallel segments (4WD on a plane, oblique stance on two
        treads).  The cluster orientation is then fixed by the offset
        between the two lines; the root nearest `lam_guess` is returned.
        """
        if abs(seg_i.beta - seg_j.beta) > 1e-6:
            raise ValueError("mode 'D' needs parallel segments")
        n = seg_i.n
        offset = float(n @ (np.array([seg_j.x0, seg_j.z0])
                            - np.array([seg_i.x0, seg_i.z0])))

        def gap(lam):
            psi = -lam - WHEEL_OFFSET[i]
            ai, aj = psi + WHEEL_OFFSET[i], psi + WHEEL_OFFSET[j]
            d = self.p.R * np.array([math.sin(aj) - math.sin(ai),
                                     -(math.cos(aj) - math.cos(ai))])
            return float(n @ d) - offset
        return _newton(gap, lam_guess)

    def leg_angle_pinned(self, i, j, centre, seg_j: Segment,
                         lam_guess: float) -> float:
        """Leg angle of pinned wheel i at which wheel j rests on seg_j."""
        n = seg_j.n
        p0 = np.array([seg_j.x0, seg_j.z0])

        def gap(lam):
            psi = -lam - WHEEL_OFFSET[i]
            ai, aj = psi + WHEEL_OFFSET[i], psi + WHEEL_OFFSET[j]
            cj = np.asarray(centre) + self.p.R * np.array(
                [math.sin(aj) - math.sin(ai), -(math.cos(aj) - math.cos(ai))])
            return float(n @ (cj - p0)) - self.p.r
        return _newton(gap, lam_guess)

    # ------------------------------------------------------------------
    # Impact
    # ------------------------------------------------------------------

    def impact(self, q, v, contact_jacobian):
        """
        Plastic impact: velocity just after the constraints `contact_jacobian`
        (rows, in floating-base coordinates) become active.
        """
        M = self.mass_matrix(q)
        J = np.atleast_2d(contact_jacobian)
        Minv_Jt = np.linalg.solve(M, J.T)
        return np.asarray(v, float) - Minv_Jt @ np.linalg.solve(
            J @ Minv_Jt, J @ np.asarray(v, float))

    def contact_rows(self, q, kind, i, seg_or_centre=None, j=None, seg_j=None):
        """Constraint Jacobian rows of a mode at floating-base q (numeric)."""
        e_w = np.array([[0, 0, 0, 0, 1.0]])
        Jc = np.array(self._jc[i](q))
        if kind in ('S', 'D'):
            seg = seg_or_centre
            rows = [seg.n @ Jc, seg.t @ Jc - self.p.r * e_w[0]]
        else:
            rows = [Jc[0], Jc[1], e_w[0]]
        if j is not None:
            rows.append(seg_j.n @ np.array(self._jc[j](q)))
        return np.vstack(rows)


def discretize_batch(A, B, c, dt):
    """
    Exact zero-order-hold discretisation of z_dot = A_k z + B_k u + c_k for
    a batch of N systems at once (same result as mpc_plant.discretize, via
    a scaled-and-squared Taylor series on the augmented matrices).
    """
    N, n, m = A.shape[0], A.shape[1], B.shape[2]
    Maug = np.zeros((N, n + m + 1, n + m + 1))
    Maug[:, :n, :n] = A
    Maug[:, :n, n:n + m] = B
    Maug[:, :n, n + m] = c
    Maug *= dt
    norm = np.abs(Maug).sum(axis=2).max()
    squarings = max(0, int(math.ceil(math.log2(max(norm, 1e-12)))) + 1)
    Maug /= 2.0 ** squarings
    E = np.tile(np.eye(n + m + 1), (N, 1, 1))
    term = E.copy()
    for k in range(1, 9):
        term = term @ Maug / k
        E += term
    for _ in range(squarings):
        E = E @ E
    return E[:, :n, :n], E[:, :n, n:n + m], E[:, :n, n + m]


def _newton(fun, x0, tol=1e-12, h=1e-6):
    x = x0
    for _ in range(50):
        fx = fun(x)
        if abs(fx) < tol:
            break
        d = (fun(x + h) - fun(x - h)) / (2.0 * h)
        if abs(d) < 1e-12:
            break
        x -= max(-0.3, min(0.3, fx / d))
    return x
