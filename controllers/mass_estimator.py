"""
Online estimate of the body mass scale from the hub torque.

The body hangs on the hub joint, so its pitch equation involves nothing but
the body itself, the motion of the hub axis and the torques at the joint
(theta = body pitch, forward positive; x, z = hub axis; l = hub -> body CoG):

    kappa * [ (I_b + m_b l^2) theta_dd
              + m_b l (cos(theta) x_dd - sin(theta) z_dd)
              - m_b g l sin(theta) ]            =  u_t - u_d - c (hub rate)

kappa scales the configured body mass and inertia (1 = as configured).  The
bracket (phi) is known from the measured motion and the right-hand side
(tau) from the commanded torques, so kappa is their least-squares ratio.  It
holds in every contact mode, since the contacts act on the cluster, not on
the body.

The estimate is only excited when the body leans: at rest upright phi is
zero.  A step plan leans the body 18 deg back in its first phase, which is
enough to have kappa before the weight transfer that depends on it.
"""

from __future__ import annotations

import math


class BodyScaleEstimator:
    """Recursive least squares for kappa on low-passed phi and tau."""

    def __init__(self, params, period: float, tau_filter: float = 0.10,
                 tau_rate: float = 0.05, phi_min: float = 0.5,
                 memory: float = 4.0, info_min: float = 80.0,
                 v_max: float = 0.3, residual_max: float = 1.0,
                 kappa_min: float = 0.8, kappa_max: float = 1.25):
        p = params
        self.J = p.I_body + p.m_body * p.l_cog ** 2
        self.ml = p.m_body * p.l_cog
        self.g = p.g
        self.R = p.R
        self.c_hub = p.c_hub
        self.T = period
        self.k_f = period / tau_filter     # low-pass on phi and tau
        self.k_r = period / tau_rate       # low-pass on the rates before
                                           # they are differentiated
        self.phi_min = phi_min             # Nm, below this there is no signal
        self.forget = 1.0 - period / memory
        self.info_min = info_min           # sum(phi^2) needed to trust it
                                           # (a quarter second leaning 15 deg)
        self.v_max = v_max                 # m/s: learn only nearly at rest
        self.residual_max = residual_max   # Nm: samples further off are
                                           # disturbances, not mass
        self.kappa_min, self.kappa_max = kappa_min, kappa_max
        self.reset()

    def reset(self):
        self._rates = None                 # filtered (theta_d, v, lam_d,
                                           #           theta, lam, tau)
        self._phi_f = 0.0
        self._tau_f = 0.0
        self._warm = 0
        self.S_pp = 0.0
        self.S_pt = 0.0
        self.kappa = 1.0

    @property
    def ready(self) -> bool:
        return self.S_pp >= self.info_min

    def update(self, theta, theta_dot, v, lam, lam_dot, u_d, u_t, hub_rate,
               valid: bool = True) -> float:
        """
        One control tick.

        theta, theta_dot   body pitch and rate (forward positive)
        v                  speed of the grounded wheel's centre
        lam, lam_dot       leg angle and rate (0 while the leg is locked)
        u_d, u_t           drive and hub torques applied over the last tick
        hub_rate           hub joint rate (body relative to the cluster)
        valid              False during flips, mode transitions and falls:
                           the filters keep running, nothing is learned
        """
        tau = u_t - u_d - self.c_hub * hub_rate
        raw = (theta_dot, v, lam_dot, theta, lam, tau)
        if self._rates is None:
            self._rates = list(raw)
        prev = list(self._rates)
        # Every signal goes through the same low-pass, so the terms of the
        # equation stay aligned in time; the accelerations are differences
        # of the filtered rates.
        for n, x in enumerate(raw):
            self._rates[n] += self.k_r * (x - self._rates[n])
        th_dd, acc, lam_dd = ((self._rates[n] - prev[n]) / self.T
                              for n in range(3))
        lam_d, theta, lam, tau = self._rates[2:6]
        # Hub axis: x = s + R sin(lam), z = R cos(lam) above the wheel centre.
        sl, cl = math.sin(lam), math.cos(lam)
        x_dd = acc + self.R * (cl * lam_dd - sl * lam_d ** 2)
        z_dd = -self.R * (sl * lam_dd + cl * lam_d ** 2)
        st, ct = math.sin(theta), math.cos(theta)
        phi = self.J * th_dd + self.ml * (ct * x_dd - st * z_dd) \
            - self.ml * self.g * st
        self._phi_f += self.k_f * (phi - self._phi_f)
        self._tau_f += self.k_f * (tau - self._tau_f)
        # Learn only from slow, smooth motion on the spot (approaching a
        # step, the step itself, holding).  Driving is excluded: the hub's
        # vertical motion over a ramp crest or a bump is not in phi, and
        # one hard braking there once read as a body 30% lighter.  An
        # impact shows as a spike in the differentiated rates.
        calm = (abs(th_dd) < 15.0 and abs(lam_dd) < 40.0 and abs(acc) < 3.0
                and abs(self._rates[1]) < self.v_max)
        if not (valid and calm):
            self._warm = 0
            return self.kappa
        self._warm += 1
        if self._warm * self.T < 0.15 or abs(self._phi_f) < self.phi_min:
            return self.kappa
        if self.ready and abs(self._tau_f - self.kappa * self._phi_f) \
                > self.residual_max:
            return self.kappa
        self.S_pp = self.forget * self.S_pp + self._phi_f ** 2
        self.S_pt = self.forget * self.S_pt + self._phi_f * self._tau_f
        if self.ready:
            self.kappa = min(self.kappa_max,
                             max(self.kappa_min, self.S_pt / self.S_pp))
        return self.kappa
