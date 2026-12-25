"""
Local terrain map from the forward-looking terrain probe.

The probe (robot.py, `_probe_terrain`) gives the ground height at fixed
offsets ahead of the hub, relative to the ground under the hub.  This
module accumulates those scans into a ground profile along the driving
line and keeps the robot located on it:

  * a height grid (5 mm cells) for treads, floors and ramps;
  * an explicit list of vertical edges (risers and drops).  A vertical ray
    never lands on a riser face, so in one scan an edge sits somewhere
    between two rays 1 cm apart; averaged over the scans of a moving robot
    its position converges to a few millimetres;
  * the robot's position on it.  Wheel odometry drifts whenever a wheel
    slips or is blocked, which is exactly what happens on a step, so it is
    used only when there is nothing better.  While an edge is in view the
    hub's motion is read off the terrain itself: an edge that shifts 3 cm
    between two scans means the hub moved 3 cm, whatever the wheels did.
    Edges already in the map then act as landmarks that pull out the
    remaining error (ray quantisation).

Coordinates: x is the distance along the driving line in the map frame
(the odometry frame plus the correction), z the ground height, with
z = 0 under the hub at the first scan.

The profile handed to the model and the step planner is a polyline of
(x, z) vertices in the same form as terrain.terrain_profile, so
hybrid_plant.segments_from_profile applies to both.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class Edge:
    """A riser (step > 0) or a drop (step < 0) at map position x."""
    x: float
    step: float
    n: int = 1              # scans that have seen it
    miss: int = 0           # consecutive scans that should have and did not


class HubOdometry:
    """
    Dead-reckoned horizontal position of the hub axis.

    Wheel odometry measures the travel of the grounded wheel's centre along
    the ground.  The probe sits at the hub, which moves relative to that
    wheel whenever the leg angle changes (a few millimetres while
    balancing, the full wheelbase during a cluster sweep), so the hub
    position adds the leg's contribution, per side:
        hub = wheel centre + R sin(lam)
    The leg angles are taken modulo 120 deg (whichever wheel is lowest),
    so only their increments are used: the hub does not jump when the
    grounded wheel changes.  The two sides are averaged, which keeps the
    hub still during the asymmetric 4WD <-> 2WD transition (one side's
    contact moves forward, the other's back).

    This is only as good as the wheel odometry: a wheel that spins against
    a riser, or creeps under load, moves the estimate without moving the
    robot.  TerrainMap corrects it against the terrain.
    """

    def __init__(self, triplet_radius: float):
        self.R = triplet_radius
        self.x = 0.0
        self._s = None
        self._lam = None

    def reset(self):
        self.x = 0.0
        self._s = None
        self._lam = None

    def update(self, wheel_position: float, lam_L: float, lam_R: float,
               slope: float = 0.0) -> float:
        """wheel_position: wheel odometry (m); lam_L, lam_R: leg angle of
        the lowest wheel of each side (rad); slope: ground inclination
        under the wheels (rad)."""
        if self._s is not None:
            leg = 0.0
            for lam, prev in ((lam_L, self._lam[0]), (lam_R, self._lam[1])):
                dlam = (lam - prev + math.pi / 3.0) % (2.0 * math.pi / 3.0) \
                    - math.pi / 3.0
                leg += 0.5 * self.R * (math.sin(prev + dlam) - math.sin(prev))
            self.x += (wheel_position - self._s) * math.cos(slope) + leg
        self._s = wheel_position
        self._lam = (lam_L, lam_R)
        return self.x


class TerrainMap:
    """Ground profile ahead of and under the robot, in the map frame."""

    def __init__(self, cell: float = 0.005, x_min: float = -2.0,
                 x_max: float = 14.0, jump: float = 0.02,
                 match_dist: float = 0.04, landmark_scans: int = 8,
                 corr_gain: float = 0.3, corr_gain_fast: float = 0.8,
                 fit_tol: float = 0.004, forget_scans: int = 6):
        self.cell = cell
        self.x_min = x_min
        self.n_cells = int(round((x_max - x_min) / cell))
        self.h = np.zeros(self.n_cells)
        self.w = np.zeros(self.n_cells, dtype=int)
        self.jump = jump                  # height change that counts as an edge
        self.match_dist = match_dist      # scan edge <-> map edge association
        self.landmark_scans = landmark_scans
        self.corr_gain = corr_gain            # small innovations: average the
                                              # 1 cm ray quantisation
        self.corr_gain_fast = corr_gain_fast  # large ones: a wheel is slipping,
                                              # follow the terrain at once
        self.fit_tol = fit_tol            # polyline fit tolerance (m)
        self.forget_scans = forget_scans  # scans that must miss an edge to drop it
        self.z_hub = 0.0                  # ground height under the hub
        self.track_dist = 0.06            # same edge in two consecutive scans
        self._prev_edges = []             # [(offset from the hub, step)]
        self._prev_odom = None
        self.edge_referenced = False      # last motion came from the terrain
        self.edges: list[Edge] = []
        self.offset = 0.0                 # x_map = x_odom + offset
        self.x = 0.0                      # hub position in the map frame
        self.scans = 0

    # ------------------------------------------------------------------

    def reset(self):
        self.h[:] = 0.0
        self.w[:] = 0
        self.edges = []
        self.offset = 0.0
        self.x = 0.0
        self.z_hub = 0.0
        self.scans = 0
        self._prev_edges = []
        self._prev_odom = None
        self.edge_referenced = False

    def _idx(self, x):
        return int(round((x - self.x_min) / self.cell))

    def locate(self, x_odom: float) -> float:
        """Hub position in the map frame for an odometry position."""
        return x_odom + self.offset

    # ------------------------------------------------------------------
    # Update from one scan
    # ------------------------------------------------------------------

    def update(self, x_odom: float, offsets, heights) -> float:
        """
        Integrate one probe scan taken with the hub at odometry position
        x_odom.  Returns the hub position in the map frame.
        """
        offsets = np.asarray(offsets, float)
        heights = np.asarray(heights, float)

        # --- Edges in this scan, relative to the hub ---
        dh = np.diff(heights)
        k_edges = np.nonzero(np.abs(dh) > self.jump)[0]
        rel_edges = [(0.5 * (offsets[k] + offsets[k + 1]), float(dh[k]))
                     for k in k_edges]

        # --- Hub motion since the last scan, from the terrain when an edge
        #     is visible in both scans (it cannot slip), else from odometry ---
        self.edge_referenced = False
        if self._prev_odom is not None:
            shifts = []
            for d, step in rel_edges:
                same = [dp for dp, sp in self._prev_edges
                        if sp * step > 0.0 and abs(sp - step) < 0.5 * abs(step)
                        and abs(dp - d) < self.track_dist]
                if same:
                    shifts.append(min(same, key=lambda dp: abs(dp - d)) - d)
            if shifts:
                moved = float(np.median(shifts))        # hub forward travel
                self.offset += moved - (x_odom - self._prev_odom)
                self.edge_referenced = True
        self._prev_edges = rel_edges
        self._prev_odom = x_odom
        x = x_odom + self.offset
        scan_edges = [(x + d, step) for d, step in rel_edges]

        # --- Landmarks: pull out what is left (ray quantisation) ---
        innov = []
        matched = []
        for xe, step in scan_edges:
            best = None
            for e in self.edges:
                if e.step * step > 0.0 and abs(e.step - step) < 0.5 * abs(e.step) + 0.01:
                    d = abs(e.x - xe)
                    if d < self.match_dist and (best is None or d < abs(best.x - xe)):
                        best = e
            matched.append(best)
            if best is not None and best.n >= self.landmark_scans:
                innov.append(best.x - xe)
        if innov:
            mean = float(np.mean(innov))
            gain = self.corr_gain if abs(mean) < 0.01 else self.corr_gain_fast
            corr = gain * mean
            self.offset += corr
            x += corr
            scan_edges = [(xe + corr, step) for xe, step in scan_edges]

        # --- Update / create edges; forget the ones a scan looks straight
        #     at and does not see (left behind by an odometry slip) ---
        seen = set()
        for (xe, step), e in zip(scan_edges, matched):
            if e is None:
                e = Edge(xe, step)
                self.edges.append(e)
            else:
                e.n += 1
                e.miss = 0
                a = 1.0 / min(e.n, 50)
                e.x += a * (xe - e.x)
                e.step += a * (step - e.step)
            seen.add(id(e))
        lo, hi = x + offsets[0] + 0.03, x + offsets[-1] - 0.03
        for e in self.edges:
            if id(e) not in seen and lo < e.x < hi:
                e.miss += 1
        self.edges = [e for e in self.edges if e.miss < self.forget_scans]
        self.edges.sort(key=lambda e: e.x)

        # --- Cells this scan covers ---
        i0, i1 = self._idx(x + offsets[0]), self._idx(x + offsets[-1])
        i0, i1 = max(i0, 0), min(i1, self.n_cells - 1)
        if i1 > i0:
            cells = np.arange(i0, i1 + 1)
            xc = self.x_min + cells * self.cell
            d = xc - x
            # Linear between rays on a continuous surface; across an edge
            # each cell takes the nearer ray (the surface is a step there).
            k = np.clip(np.searchsorted(offsets, d) - 1, 0, len(offsets) - 2)
            frac = np.clip((d - offsets[k]) / (offsets[k + 1] - offsets[k]), 0.0, 1.0)
            is_edge = np.abs(dh[k]) > self.jump
            frac = np.where(is_edge, np.round(frac), frac)
            rel = heights[k] + frac * dh[k]        # relative to under the hub

            # --- Ground height under the hub: the level at which this scan
            #     agrees with what the map already holds ahead (median, away
            #     from edges).  This does not depend on the position being
            #     right, so a slip cannot put the scan on the wrong level ---
            ok = (self.w[cells] >= 3) & ~is_edge
            for e in self.edges:
                ok &= np.abs(xc - e.x) > 0.015
            if ok.sum() >= 5:
                self.z_hub = float(np.median(self.h[cells][ok] - rel[ok]))
            z = self.z_hub + rel
            # Average the noise, but take a gross disagreement nearly at
            # face value: after a slip the map under the scan is stale.
            a = 1.0 / np.minimum(self.w[cells] + 1, 10)
            a = np.where(np.abs(z - self.h[cells]) > 0.5 * self.jump, 0.7, a)
            self.h[cells] += a * (z - self.h[cells])
            self.w[cells] += 1
        self.x = x
        self.scans += 1
        return x

    def _nearest_height(self, i):
        valid = np.nonzero(self.w > 0)[0]
        if len(valid) == 0:
            return 0.0
        return float(self.h[valid[np.argmin(np.abs(valid - i))]])

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def height(self, x: float) -> float:
        """Ground height at map position x (nearest observed cell)."""
        i = min(max(self._idx(x), 0), self.n_cells - 1)
        return float(self.h[i]) if self.w[i] > 0 else self._nearest_height(i)

    def landmarks(self):
        """Edges seen often enough to be trusted."""
        return [e for e in self.edges if e.n >= self.landmark_scans]

    def next_edge(self, x: float, min_step: float = 0.0):
        """First trusted edge ahead of x (optionally at least min_step high)."""
        for e in self.landmarks():
            if e.x > x and abs(e.step) >= min_step:
                return e
        return None

    def slope(self, x: float, half_window: float = 0.06) -> float:
        """Ground inclination (rad) around x, edges excluded."""
        xs, zs = self._cells(x - half_window, x + half_window)
        if len(xs) < 4:
            return 0.0
        return math.atan(float(np.polyfit(xs, zs, 1)[0]))

    def _cells(self, x_from, x_to, edge_margin: float = 0.012):
        """Observed cells in [x_from, x_to] that are clear of every edge."""
        i0 = max(self._idx(x_from), 0)
        i1 = min(self._idx(x_to), self.n_cells - 1)
        if i1 < i0:
            return np.array([]), np.array([])
        idx = np.arange(i0, i1 + 1)
        xs = self.x_min + idx * self.cell
        ok = self.w[idx] > 0
        for e in self.edges:
            ok &= np.abs(xs - e.x) > edge_margin
        return xs[ok], self.h[idx][ok]

    def profile(self, x_from: float, x_to: float):
        """
        Ground polyline [(x, z), ...] between two map positions: straight
        pieces fitted to the height grid, split at the trusted edges
        (vertical pieces) and wherever the slope changes (ramp ends).
        """
        cuts = [e for e in self.landmarks() if x_from < e.x < x_to]
        bounds = [x_from] + [e.x for e in cuts] + [x_to]
        verts = []
        for a, b in zip(bounds[:-1], bounds[1:]):
            xs, zs = self._cells(a, b)
            if len(xs) < 2:
                continue
            pieces = self._fit_pieces(xs, zs)
            for n, (xa, xb, slope, icpt) in enumerate(pieces):
                # Extend the outer pieces to the bounds (the cells next to
                # an edge were left out of the fit).
                xa = a if n == 0 else xa
                xb = b if n == len(pieces) - 1 else xb
                verts.append((xa, slope * xa + icpt))
                verts.append((xb, slope * xb + icpt))
        # Merge the junctions of consecutive pieces on a continuous surface.
        out = []
        for v in verts:
            if out and abs(v[0] - out[-1][0]) < 1e-9 and abs(v[1] - out[-1][1]) < self.jump:
                out[-1] = (v[0], 0.5 * (v[1] + out[-1][1]))
            else:
                out.append(v)
        return out

    def _fit_pieces(self, xs, zs):
        """Split-and-fit: [(x_start, x_end, slope, intercept), ...]."""
        def fit(lo, hi):
            if hi - lo < 2:
                return 0.0, float(zs[lo:hi + 1].mean())
            s, c = np.polyfit(xs[lo:hi + 1], zs[lo:hi + 1], 1)
            return float(s), float(c)

        def split(lo, hi):
            # Chord from first to last point; split at the worst deviation.
            x0, z0, x1, z1 = xs[lo], zs[lo], xs[hi], zs[hi]
            if hi - lo < 6:
                return [(lo, hi)]
            chord = z0 + (z1 - z0) * (xs[lo:hi + 1] - x0) / max(x1 - x0, 1e-9)
            dev = np.abs(zs[lo:hi + 1] - chord)
            k = int(np.argmax(dev))
            if dev[k] <= self.fit_tol or k < 3 or (hi - lo) - k < 3:
                return [(lo, hi)]
            return split(lo, lo + k) + split(lo + k, hi)

        spans = split(0, len(xs) - 1)
        pieces = []
        for lo, hi in spans:
            s, c = fit(lo, hi)
            pieces.append([xs[lo], xs[hi], s, c])
        # Put each junction where the two fitted lines actually cross.
        for p, q in zip(pieces[:-1], pieces[1:]):
            if abs(p[2] - q[2]) > 1e-6:
                xc = (q[3] - p[3]) / (p[2] - q[2])
                if p[0] < xc < q[1]:
                    p[1] = q[0] = xc
        return [tuple(p) for p in pieces]
