"""
Stair-step trajectory library for the MPC controller.

A step is climbed in the single-contact (2WD) stance in two phases:

  SWEEP  standing on wheel W0 a standoff behind the riser, the cluster
         rotates forward until the next wheel W1 touches the upper tread;
  PULL   after the touchdown impact the robot stands on W1 and pulls the
         hub up and over it, ending at rest in the 2WD stance on the tread.

Both phases use the flat-ground SINGLE_CONTACT model of mpc_plant (the
contact wheel changes at the touchdown, the ground height under it does
not enter the dynamics).  What is stair specific is geometry:

  * the leg angle at which W1 touches a tread `h` above W0's ground,
  * where W1 may land: far enough onto the tread not to roll off, but
    close enough to the edge that the triplet plate between W0 and the
    hub clears the riser's corner (the plate outline is checked
    explicitly, see `StepGeometry`),
  * W0 must stay behind the riser wall,
  * the touchdown impact (inelastic, W1 sticks; angular momentum about
    the new contact and the body's momentum about the hub are conserved).

`optimize_step` solves a direct-collocation problem for one riser height
with these constraints and stores the result as a `StepTrajectory`:
time-stamped state / input references, the contact wheel per node, and
the discretised linear model between nodes for the LTV MPC.  A
`StepLibrary` holds one trajectory per height bin and is built offline by
tools/optimize_step.py.

Frames: x forward, z up.  The riser wall is at x = 0, the lower ground at
z = 0 and the upper tread at z = h (x > 0).  State positions are those of
the *current* contact wheel's centre (the model's `s`) measured from the
wall; the hub follows from the leg angle.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import optimize

from .mpc_plant import NX, NU, ContactMode, PlanarPlant, discretize

_PI_3 = math.pi / 3.0
_2PI_3 = 2.0 * math.pi / 3.0
_SINGLE = ContactMode.SINGLE_CONTACT


# ----------------------------------------------------------------------
# Geometry
# ----------------------------------------------------------------------

def touchdown_leg_angle(R: float, h: float) -> float:
    """
    Leg angle at which the wheel 60 deg ahead of the hub (120 deg ahead
    of the contact wheel on the cluster) touches a tread `h` above the
    contact wheel's ground:  R (cos lam + cos(lam + 60 deg)) = h.
    60 deg on level ground, 0 at the 1.5 R ceiling.
    """
    target = min(max(h, 0.0), 1.5 * R - 1e-6) / R
    lo, hi = 0.0, _PI_3
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if math.cos(mid) + math.cos(mid + _PI_3) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def next_wheel_offset(R: float, lam: float):
    """Position of the wheel 60 deg ahead of the hub, relative to the contact wheel centre."""
    return (R * (math.sin(lam) + math.sin(lam + _PI_3)),
            R * (math.cos(lam) + math.cos(lam + _PI_3)))


def _rot(a: float) -> np.ndarray:
    """Matrix that maps (sin b, cos b) to (sin(b + a), cos(b + a))."""
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, s], [-s, c]])


def _signed_dist_convex(poly: np.ndarray, pt: np.ndarray) -> float:
    """Signed distance from `pt` to a convex CCW polygon: negative inside."""
    n = len(poly)
    inside = True
    best = math.inf
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        e = b - a
        L = math.hypot(e[0], e[1])
        cross = (e[0] * (pt[1] - a[1]) - e[1] * (pt[0] - a[0])) / L
        if cross < 0.0:
            inside = False
        t = max(0.0, min(1.0, ((pt - a) @ e) / (L * L)))
        d = float(np.linalg.norm(a + t * e - pt))
        best = min(best, d)
    return -best if inside else best


def _dist_to_step(pt, h: float) -> float:
    """Signed distance from a point to the step block {x >= 0, z <= h}."""
    x, z = float(pt[0]), float(pt[1])
    if x >= 0.0 and z <= h:
        return -min(x, h - z)
    if x < 0.0 and z <= h:
        return -x
    if x >= 0.0:
        return z - h
    return math.hypot(x, z - h)


def simplify_polygon(poly: np.ndarray, tol: float = 0.0015) -> np.ndarray:
    """Drop vertices that lie within `tol` of the chord between their neighbours."""
    pts = [p for p in poly]
    changed = True
    while changed and len(pts) > 3:
        changed = False
        for i in range(len(pts)):
            a, b, c = pts[i - 1], pts[i], pts[(i + 1) % len(pts)]
            e = c - a
            d = abs(e[0] * (b[1] - a[1]) - e[1] * (b[0] - a[0])) / math.hypot(*e)
            if d < tol:
                pts.pop(i)
                changed = True
                break
    return np.array(pts)


@dataclass
class StepGeometry:
    """Planar collision shapes of the robot and the step, for the optimiser."""
    R: float                        # triplet circumradius
    r: float                        # wheel radius
    plate: np.ndarray               # (n, 2) convex CCW outline of the triplet
                                    # plate in the cluster frame at the
                                    # 4WD tie pose (x forward, z up)
    wheel_angles: tuple = (0.0, _2PI_3, -_2PI_3)   # wheels from up, tie pose
    clearance: float = 0.008        # m, required margin to the step

    def cluster_rotation(self, lam: float, wheel: int) -> float:
        """Cluster rotation that puts `wheel` at lam + 180 deg from up (the contact)."""
        return lam + math.pi - self.wheel_angles[wheel]

    def hub_of(self, s: float, z_ground: float, lam: float):
        return np.array([s + self.R * math.sin(lam),
                         z_ground + self.r + self.R * math.cos(lam)])

    def clearances(self, s: float, z_ground: float, lam: float,
                   wheel: int, h: float):
        """
        Signed clearances (m) of the plate and of the two free wheels to
        the step block {x >= 0, z <= h}.  Entries must be >= 0.
        """
        hub = self.hub_of(s, z_ground, lam)
        psi = self.cluster_rotation(lam, wheel)
        Rm = _rot(psi)
        pts = hub + self.plate @ Rm.T
        corner = np.array([0.0, h])
        out = [_signed_dist_convex(pts, corner) - self.clearance,
               min(_dist_to_step(q, h) for q in pts) - self.clearance]
        for k in range(3):
            if k == wheel:
                continue
            a = self.wheel_angles[k] + psi
            c = hub + self.R * np.array([math.sin(a), math.cos(a)])
            # spheres may touch (the landing wheel does, at touchdown)
            out.append(_dist_to_step(c, h) - self.r)
            out.append(c[1] - self.r)                  # above the lower floor
        return np.array(out)

    N_CLEAR = 6


def contact_force(plant: PlanarPlant, z: np.ndarray, u: np.ndarray):
    """
    Ground reaction (F_x, F_z) at the single contact from the momentum
    rate of all point masses (N).  Used for the friction-cone constraint.
    """
    p = plant.p
    m_tot = p.m_total

    def v_cog(zz):
        q = np.array([zz[0], zz[4], zz[2]])
        qd = np.array([zz[1], zz[5], zz[3]])
        mv = np.zeros(2)
        for m, _, J in plant._point_masses(q[1], q[2]):
            mv += m * (J @ qd)
        return mv / m_tot

    f = plant.dynamics(ContactMode.SINGLE_CONTACT, z, u)
    eps = 1e-5
    a = (v_cog(z + eps * f) - v_cog(z - eps * f)) / (2.0 * eps)
    return m_tot * a[0], m_tot * (p.g + a[1])


# ----------------------------------------------------------------------
# Touchdown impact
# ----------------------------------------------------------------------

def impact_map(plant: PlanarPlant, z: np.ndarray, h: float) -> np.ndarray:
    """
    Map the state on wheel W0 at the touchdown of W1 onto the state of the
    two-contact stance (W0 on the floor, W1 on the tread, leg locked) in
    W1's contact frame, positions still measured from the wall.

    Rigid inelastic impact in generalised coordinates q = (s, lam, theta):
    W1 sticking (no vertical velocity, no rim slip: the belt spins every
    wheel at W0's rolling rate) both reduce to lam_dot = 0, so the
    impulse acts on the lam row only and the s and theta rows of the
    generalised momentum M q_dot are conserved.
    """
    s, sd, th, thd, lam, lamd = z
    R = plant.p.R
    M = plant.mass_matrix_single(lam, th)
    qd = np.array([sd, lamd, thd])
    pm = M @ qd
    rows = [0, 2]
    sd1, thd1 = np.linalg.solve(M[np.ix_(rows, rows)], pm[rows])
    dx, _ = next_wheel_offset(R, lam)
    return np.array([s + dx, sd1, th, thd1, lam - _2PI_3, 0.0])


# ----------------------------------------------------------------------
# Trajectory container and library
# ----------------------------------------------------------------------

MODE_SWEEP, MODE_ROLL_IN, MODE_PULL = 0, 1, 2
_MODE_CONTACT = {MODE_SWEEP: ContactMode.SINGLE_CONTACT,
                 MODE_ROLL_IN: ContactMode.OBLIQUE,
                 MODE_PULL: ContactMode.SINGLE_CONTACT}


@dataclass
class StepTrajectory:
    h: float
    t: np.ndarray                  # (K,) node times
    z: np.ndarray                  # (K, NX) state, contact-wheel frame
    u: np.ndarray                  # (K, NU) feed-forward input
    wheel: np.ndarray              # (K,) 0 = on W0 (sweep), 1 = on W1
    mode: np.ndarray               # (K,) MODE_SWEEP / MODE_ROLL_IN / MODE_PULL
    k_td: int                      # first node on W1
    A: np.ndarray                  # (K, NX, NX) continuous linearisation at node k
    B: np.ndarray                  # (K, NX, NU)
    c: np.ndarray                  # (K, NX)
    J: np.ndarray                  # (NX, NX) linearised touchdown map z_B0 = J z_A_end + j
    j: np.ndarray                  # (NX,)
    standoff: float                # W0 centre x at the start (negative)
    landing: float                 # W1 centre x on the tread
    cost: float = 0.0
    feasible: bool = True

    @property
    def duration(self) -> float:
        return float(self.t[-1])

    @property
    def t_td(self) -> float:
        return float(self.t[self.k_td])


class StepLibrary:
    """Height-indexed set of step trajectories (see tools/optimize_step.py)."""

    _ARRAYS = ('t', 'z', 'u', 'wheel', 'mode', 'A', 'B', 'c', 'J', 'j')

    def __init__(self, entries=None):
        self.entries = dict(entries or {})

    @property
    def heights(self):
        return sorted(self.entries)

    def lookup(self, h: float, tol: float = 0.0075):
        """Nearest feasible entry within `tol` of h, else None."""
        best, best_d = None, tol
        for hk, tr in self.entries.items():
            d = abs(hk - h)
            if tr.feasible and d <= best_d:
                best, best_d = tr, d
        return best

    def save(self, path: str):
        blob = {}
        for hk, tr in self.entries.items():
            key = f"h{int(round(hk * 1000)):03d}_"
            for name in self._ARRAYS:
                blob[key + name] = getattr(tr, name)
            blob[key + 'meta'] = np.array([tr.h, tr.k_td, tr.standoff,
                                           tr.landing, tr.cost,
                                           float(tr.feasible)])
        np.savez_compressed(path, **blob)

    @classmethod
    def load(cls, path: str) -> 'StepLibrary':
        blob = np.load(path)
        keys = sorted({k.split('_')[0] for k in blob.files})
        entries = {}
        for key in keys:
            meta = blob[key + '_meta']
            arrays = {name: blob[f"{key}_{name}"] for name in cls._ARRAYS}
            tr = StepTrajectory(
                h=float(meta[0]), k_td=int(meta[1]), standoff=float(meta[2]),
                landing=float(meta[3]), cost=float(meta[4]),
                feasible=bool(meta[5] > 0.5), **arrays)
            entries[tr.h] = tr
        return cls(entries)


# ----------------------------------------------------------------------
# Direct collocation
# ----------------------------------------------------------------------

@dataclass
class StepLimits:
    """Bounds used by the optimiser (physical limits, not tuning)."""
    u_d_max: float                 # Nm, total drive torque
    u_t_max: float                 # Nm, total hub torque
    theta_max: float = 0.6         # rad, body lean during the manoeuvre
    v_td_max: float = 0.25         # m/s, W1 vertical speed at touchdown
    landing_min: float = 0.03      # m, W1 centre in from the edge, at least
    landing_max: float = 0.15      # m, ... at most (plate clearance decides)
    standoff_max: float = 0.20     # m, W0 no further back than this
    mu: float = 0.6                # friction cone used by the optimiser


class _Block:
    """A constraint block: rows = fun(x[cols]), Jacobian by finite differences."""

    def __init__(self, fun, cols, size):
        self.fun, self.cols, self.size = fun, np.asarray(cols), size


@dataclass
class _Phase:
    mode: int
    N: int
    wheel: int                     # contact wheel index for the geometry
    z_ground: float


class _Transcription:
    """
    Variables: [T_0 .. T_{P-1}, then (z, u) per node of each phase].

    Phases: SWEEP (single contact on W0), ROLL_IN (two contacts, leg
    locked, until W0 unloads), PULL (single contact on W1).
    """

    NW = NX + NU

    def __init__(self, plant, geom, lim, h, NA, NB, NC, w_u, w_theta, w_time):
        self.plant, self.geom, self.lim, self.h = plant, geom, lim, h
        self.w_u, self.w_theta, self.w_time = w_u, w_theta, w_time
        self.w_v = 1.0          # base-velocity weight: keep the contact wheel still
        self.lam_td = touchdown_leg_angle(plant.p.R, h)
        self.lam1 = self.lam_td - _2PI_3
        self.reach, _ = next_wheel_offset(plant.p.R, self.lam_td)
        self.phases = [_Phase(MODE_SWEEP, NA, 0, 0.0),
                       _Phase(MODE_ROLL_IN, NB, 2, h),
                       _Phase(MODE_PULL, NC, 2, h)]
        self.P = len(self.phases)
        self.offset = []
        o = self.P
        for ph in self.phases:
            self.offset.append(o)
            o += (ph.N + 1) * self.NW
        self.n = o
        self.eq_blocks = self._build_eq()
        self.ineq_blocks = self._build_ineq()
        self.n_eq = sum(b.size for b in self.eq_blocks)
        self.n_ineq = sum(b.size for b in self.ineq_blocks)

    # --- indexing -----------------------------------------------------------

    def node(self, phase, k):
        base = self.offset[phase] + k * self.NW
        return np.arange(base, base + self.NW)

    def split(self, x):
        T = [x[i] for i in range(self.P)]
        Z, U = [], []
        for i, ph in enumerate(self.phases):
            blk = x[self.offset[i]:self.offset[i] + (ph.N + 1) * self.NW]
            blk = blk.reshape(ph.N + 1, self.NW)
            Z.append(blk[:, :NX])
            U.append(blk[:, NX:])
        return T, Z, U

    # --- cost ---------------------------------------------------------------

    def cost(self, x):
        r = self.cost_residuals(x)
        return float(r @ r)

    def cost_grad(self, x):
        r = self.cost_residuals(x)
        return 2.0 * (self.cost_residuals_jac(x).T @ r)

    def cost_residuals(self, x):
        """Residual vector r with r'r == cost(x), for least-squares solvers."""
        T, Z, U = self.split(x)
        Ru = np.array([self.w_u, self.w_u * 0.3])
        out = []
        for i, ph in enumerate(self.phases):
            dt = T[i] / ph.N
            out.append((U[i] * np.sqrt(dt * Ru)).ravel())
            out.append(np.sqrt(dt * self.w_theta) * Z[i][:, 2])
            out.append(np.sqrt(dt * self.w_v) * Z[i][:, 1])
            out.append(np.sqrt(dt * 0.05) * Z[i][:, 3])
        out.append([math.sqrt(self.w_time * sum(T))])
        return np.concatenate([np.atleast_1d(o) for o in out])

    def cost_residuals_jac(self, x, eps=1e-7):
        r0 = self.cost_residuals(x)
        J = np.zeros((len(r0), self.n))
        for col in range(self.P):
            xp, xm = x.copy(), x.copy()
            xp[col] += eps
            xm[col] -= eps
            J[:, col] = (self.cost_residuals(xp) - self.cost_residuals(xm)) / (2 * eps)
        T, _, _ = self.split(x)
        Ru = np.array([self.w_u, self.w_u * 0.3])
        r = 0
        for i, ph in enumerate(self.phases):
            dt = T[i] / ph.N
            n_nodes = ph.N + 1
            for k in range(n_nodes):
                cols = self.node(i, k)
                J[r + 2 * k, cols[NX]] = math.sqrt(dt * Ru[0])
                J[r + 2 * k + 1, cols[NX + 1]] = math.sqrt(dt * Ru[1])
            r += 2 * n_nodes
            for w, idx in ((self.w_theta, 2), (self.w_v, 1), (0.05, 3)):
                for k in range(n_nodes):
                    J[r + k, self.node(i, k)[idx]] = math.sqrt(dt * w)
                r += n_nodes
        return J

    # --- constraint blocks ------------------------------------------------------

    def _defect(self, mode, N):
        plant = self.plant
        cm = _MODE_CONTACT[mode]

        def fun(v):
            T = v[0]
            z0, u0 = v[1:1 + NX], v[1 + NX:1 + self.NW]
            z1, u1 = v[1 + self.NW:1 + self.NW + NX], v[1 + self.NW + NX:]
            dt = T / N
            f0 = plant.dynamics(cm, z0, u0)
            f1 = plant.dynamics(cm, z1, u1)
            return z1 - z0 - 0.5 * dt * (f0 + f1)
        return fun

    def _build_eq(self):
        blocks = []
        for i, ph in enumerate(self.phases):
            fun = self._defect(ph.mode, ph.N)
            for k in range(ph.N):
                cols = np.concatenate([[i], self.node(i, k), self.node(i, k + 1)])
                blocks.append(_Block(fun, cols, NX))
        # start at rest, upright, hub over W0 (s free)
        blocks.append(_Block(lambda v: v[1:NX], self.node(0, 0), NX - 1))
        # touchdown leg angle at the end of the sweep
        lam_td = self.lam_td
        blocks.append(_Block(lambda v: np.array([v[4] - lam_td]),
                             self.node(0, self.phases[0].N), 1))
        # impact map into the two-contact stance
        plant, h = self.plant, self.h
        blocks.append(_Block(
            lambda v: v[self.NW:self.NW + NX] - impact_map(plant, v[:NX], h),
            np.concatenate([self.node(0, self.phases[0].N), self.node(1, 0)]), NX))
        # (the leg stays locked through the roll-in by the OBLIQUE defects:
        # their lam rows are lam_{k+1} = lam_k from the impact map's value)
        # roll-in -> pull: continuity, and W0 just unloading
        NB = self.phases[1].N

        def unload(v):
            z, u = v[:NX], v[NX:self.NW]
            return np.array([plant.lock_torque(ContactMode.OBLIQUE, z, u)])
        blocks.append(_Block(unload, self.node(1, NB), 1))
        blocks.append(_Block(lambda v: v[self.NW:self.NW + NX] - v[:NX],
                             np.concatenate([self.node(1, NB), self.node(2, 0)]), NX))
        # end at rest, upright, hub over W1 (s free)
        blocks.append(_Block(lambda v: v[1:NX], self.node(2, self.phases[2].N), NX - 1))
        return blocks

    def _build_ineq(self):
        g, lim, h, plant = self.geom, self.lim, self.h, self.plant
        reach, mu = self.reach, lim.mu
        blocks = []
        NA, NB, NC = (ph.N for ph in self.phases)
        # sweep: W0 behind the wall
        for k in range(NA + 1):
            blocks.append(_Block(lambda v: np.array([-v[0] - g.r - g.clearance]),
                                 self.node(0, k), 1))
        # roll-in and pull: W1 within the landing band; roll-in: W0 behind the wall
        for k in range(NB + 1):
            blocks.append(_Block(lambda v: np.array([v[0] - lim.landing_min,
                                                     lim.landing_max - v[0],
                                                     reach - v[0] - g.r - g.clearance]),
                                 self.node(1, k), 3))
        for k in range(NC + 1):
            blocks.append(_Block(lambda v: np.array([v[0] - lim.landing_min,
                                                     lim.landing_max - v[0]]),
                                 self.node(2, k), 2))
        # touchdown: W1 lands within the band, descending gently
        def touchdown(v):
            dx, _ = next_wheel_offset(g.R, v[4])
            xl = v[0] + dx
            vz = -g.R * (math.sin(v[4]) + math.sin(v[4] + _PI_3)) * v[5]
            return np.array([xl - lim.landing_min, lim.landing_max - xl,
                             lim.v_td_max + vz])
        blocks.append(_Block(touchdown, self.node(0, NA), 3))
        # plate and free wheels clear of the step block and the floor
        for i, ph in enumerate(self.phases):
            for k in range(ph.N + 1):
                blocks.append(_Block(
                    lambda v, ph=ph: g.clearances(v[0], ph.z_ground, v[4], ph.wheel, h),
                    self.node(i, k), g.N_CLEAR))
        # contact forces: friction cone (total), and in the roll-in both
        # normal forces >= 0 (W0's from the lock torque, W1's the rest)
        def friction(v, cm):
            fx, fz = contact_force(plant, cm, v[:NX], v[NX:])
            return np.array([mu * fz - fx, mu * fz + fx])
        for i, ph in enumerate(self.phases):
            cm = _MODE_CONTACT[ph.mode]
            for k in range(ph.N + 1):
                blocks.append(_Block(lambda v, cm=cm: friction(v, cm),
                                     self.node(i, k), 2))

        def normals(v):
            z, u = v[:NX], v[NX:self.NW]
            n0 = plant.lock_torque(ContactMode.OBLIQUE, z, u) / reach
            _, fz = contact_force(plant, ContactMode.OBLIQUE, z, u)
            return np.array([n0, fz - n0])
        for k in range(NB + 1):
            blocks.append(_Block(normals, self.node(1, k), 2))
        # standoff bound
        blocks.append(_Block(lambda v: np.array([v[0] + lim.standoff_max]),
                             self.node(0, 0), 1))
        return blocks

    @staticmethod
    def _eval(blocks, x):
        return np.concatenate([b.fun(x[b.cols]) for b in blocks])

    def _jac(self, blocks, n_rows, x, eps=1e-6):
        J = np.zeros((n_rows, self.n))
        r = 0
        for b in blocks:
            v = x[b.cols].copy()
            for j in range(len(b.cols)):
                v[j] += eps
                fp = np.array(b.fun(v), dtype=float)     # copy: fun may return a view
                v[j] -= 2 * eps
                fm = np.array(b.fun(v), dtype=float)
                v[j] += eps
                J[r:r + b.size, b.cols[j]] = (fp - fm) / (2 * eps)
            r += b.size
        return J

    def eq(self, x):
        return self._eval(self.eq_blocks, x)

    def eq_jac(self, x):
        return self._jac(self.eq_blocks, self.n_eq, x)

    def ineq(self, x):
        return self._eval(self.ineq_blocks, x)

    def ineq_jac(self, x):
        return self._jac(self.ineq_blocks, self.n_ineq, x)

    def bounds(self):
        lim = self.lim
        b = [(0.3, 2.5), (0.15, 2.0), (0.3, 2.5)]
        zlo = [-1.0, -2.0, -lim.theta_max, -8.0, -math.pi, -12.0]
        zhi = [1.0, 2.0, lim.theta_max, 8.0, math.pi, 12.0]
        ulo = [-lim.u_d_max, -lim.u_t_max]
        uhi = [lim.u_d_max, lim.u_t_max]
        for ph in self.phases:
            for _ in range(ph.N + 1):
                b += list(zip(zlo, zhi)) + list(zip(ulo, uhi))
        return b

    # --- initial guess ---------------------------------------------------------

    def guess(self):
        g, lim = self.geom, self.lim
        lam_td, lam1 = self.lam_td, self.lam1
        xl = 0.5 * (lim.landing_min + min(lim.landing_max, 0.08))
        s0 = xl - self.reach
        x = np.zeros(self.n)
        x[0], x[1], x[2] = 0.8, 0.3, 0.9

        def smooth(a):
            return 10 * a ** 3 - 15 * a ** 4 + 6 * a ** 5

        def phase(mode, N, T, s, lam_a, lam_b, th_a, th_b, th_peak):
            z = np.zeros((N + 1, NX))
            for k in range(N + 1):
                a = k / N
                z[k, 0] = s
                z[k, 4] = lam_a + (lam_b - lam_a) * smooth(a)
                z[k, 2] = th_a + (th_b - th_a) * smooth(a) + th_peak * math.sin(math.pi * a)
            dt = T / N
            z[:, 5] = np.gradient(z[:, 4], dt)
            z[:, 3] = np.gradient(z[:, 2], dt)
            acc = np.zeros_like(z)
            acc[:, 5] = np.gradient(z[:, 5], dt)
            acc[:, 3] = np.gradient(z[:, 3], dt)
            cm = _MODE_CONTACT[mode]
            u = np.array([self.plant.inverse_dynamics(cm, z[k], acc[k])
                          for k in range(N + 1)])
            u[:, 0] = np.clip(u[:, 0], -lim.u_d_max, lim.u_d_max)
            u[:, 1] = np.clip(u[:, 1], -lim.u_t_max, lim.u_t_max)
            return z, u

        NA, NB, NC = (ph.N for ph in self.phases)
        parts = [phase(MODE_SWEEP, NA, x[0], s0, 0.0, lam_td, 0.0, 0.25, 0.1),
                 phase(MODE_ROLL_IN, NB, x[1], xl, lam1, lam1, 0.25, 0.4, 0.0),
                 phase(MODE_PULL, NC, x[2], xl, lam1, 0.0, 0.4, 0.0, 0.05)]
        for i, (z, u) in enumerate(parts):
            n = self.phases[i].N + 1
            x[self.offset[i]:self.offset[i] + n * self.NW] = np.hstack([z, u]).ravel()
        return x


def contact_force(plant: PlanarPlant, mode: ContactMode, z: np.ndarray,
                  u: np.ndarray):
    """
    Total ground reaction (F_x, F_z) from the momentum rate of all point
    masses (N), in any mode.  Used for the friction-cone constraint.
    """
    p = plant.p
    m_tot = p.m_total

    def v_cog(zz):
        q = np.array([zz[0], zz[4], zz[2]])
        qd = np.array([zz[1], zz[5], zz[3]])
        mv = np.zeros(2)
        for m, _, J in plant._point_masses(q[1], q[2]):
            mv += m * (J @ qd)
        return mv / m_tot

    f = plant.dynamics(mode, z, u)
    eps = 1e-5
    a = (v_cog(z + eps * f) - v_cog(z - eps * f)) / (2.0 * eps)
    return m_tot * a[0], m_tot * (p.g + a[1])


def optimize_step(plant: PlanarPlant, geom: StepGeometry, lim: StepLimits,
                  h: float, NA: int = 16, NB: int = 8, NC: int = 20,
                  w_u: float = 0.3, w_theta: float = 2.0, w_time: float = 0.05,
                  max_iter: int = 300, verbose: bool = False,
                  x0: np.ndarray | None = None) -> StepTrajectory:
    """Solve the step for one riser height and package it for the MPC."""
    tr = _Transcription(plant, geom, lim, h, NA, NB, NC, w_u, w_theta, w_time)
    if x0 is None or len(x0) != tr.n:
        x0 = tr.guess()
    lo = np.array([b[0] for b in tr.bounds()])
    hi = np.array([b[1] for b in tr.bounds()])

    # Gauss-Newton penalty continuation.  The light leg makes the
    # collocation defects badly scaled for SLSQP from a rough guess; a
    # least-squares solve of [sqrt(rho) * violations, cost residuals] is
    # robust to that, and increasing rho drives the violations to ~1e-4,
    # which the MPC absorbs when tracking.
    def violation(x):
        return np.concatenate([tr.eq(x), np.minimum(tr.ineq(x), 0.0)])

    def violation_jac(x):
        Ji = tr.ineq_jac(x)
        Ji[tr.ineq(x) >= 0.0] = 0.0
        return np.vstack([tr.eq_jac(x), Ji])

    def solve(x, rho, nfev):
        sq = math.sqrt(rho)

        def res_fun(x):
            return np.concatenate([sq * violation(x), tr.cost_residuals(x)])

        def res_jac(x):
            return np.vstack([sq * violation_jac(x), tr.cost_residuals_jac(x)])
        ls = optimize.least_squares(res_fun, x, jac=res_jac, bounds=(lo, hi),
                                    method='trf', max_nfev=nfev, xtol=1e-12,
                                    ftol=1e-12, gtol=1e-12)
        return ls.x, ls.nfev

    x = np.clip(x0, lo + 1e-9, hi - 1e-9)
    for rho, nfev in ((10.0, 30), (100.0, 30), (1e3, 30), (1e4, 30), (1e5, 20)):
        x, n = solve(x, rho, nfev)
        if verbose:
            print(f"  h={h:.3f}: rho={rho:g} |eq| {np.max(np.abs(tr.eq(x))):.1e} "
                  f"|ineq-| {max(0.0, -np.min(tr.ineq(x))):.1e} cost {tr.cost(x):.3f}"
                  f" ({n} evals)")
    eq_viol = float(np.max(np.abs(tr.eq(x))))
    ineq_viol = float(max(0.0, -np.min(tr.ineq(x))))
    feasible = bool(eq_viol < 3e-3 and ineq_viol < 3e-3)
    if verbose:
        print(f"  h={h:.3f}: eq viol {eq_viol:.2e}, ineq viol {ineq_viol:.2e}, "
              f"cost {tr.cost(x):.3f}")
    T, Z, U = tr.split(x)
    t_parts, t0 = [], 0.0
    for i, ph in enumerate(tr.phases):
        t_parts.append(t0 + np.linspace(0.0, T[i], ph.N + 1))
        t0 += T[i]
    t = np.concatenate(t_parts)
    z = np.vstack(Z)
    u = np.vstack(U)
    mode = np.concatenate([np.full(ph.N + 1, ph.mode, int) for ph in tr.phases])
    wheel = (mode > MODE_SWEEP).astype(int)
    K = len(t)
    A = np.zeros((K, NX, NX))
    B = np.zeros((K, NX, NU))
    c = np.zeros((K, NX))
    for k in range(K):
        A[k], B[k], c[k] = plant.linearize_at(_MODE_CONTACT[int(mode[k])], z[k], u[k])
    # touchdown: linearised impact map
    z_td = Z[0][-1]
    J = np.zeros((NX, NX))
    eps = 1e-6
    f0 = impact_map(plant, z_td, h)
    for i in range(NX):
        dz = np.zeros(NX)
        dz[i] = eps
        J[:, i] = (impact_map(plant, z_td + dz, h)
                   - impact_map(plant, z_td - dz, h)) / (2 * eps)
    traj = StepTrajectory(h=h, t=t, z=z, u=u, wheel=wheel, mode=mode, k_td=NA + 1,
                          A=A, B=B, c=c, J=J, j=f0 - J @ z_td,
                          standoff=float(Z[0][0, 0]), landing=float(Z[1][0, 0]),
                          cost=float(tr.cost(x)), feasible=feasible)
    traj.x_opt = x            # for warm-starting the next height
    return traj
