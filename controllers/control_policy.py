"""
The student as the balance controller, and the student in training.

'policy'   (`config.sim.controller = 'policy'`): a network
           (policy_obs.Policy, weights in `mpc.policy_path`) is given what
           the sampling controller is given and returns the two inputs
           [u_d, u_t], every `sample_fb_period`.  The goal that follows
           the commands, the stance asked and the left/right corrections
           are the sampling controller's own (GoalDrivenController).  It
           runs in real time.

'dagger'   the sampling controller with the network beside it, to record
           training data on the states the network gets the robot into
           (DAgger).  The sampler plans at every tick and its torques are
           the label recorded; which of the two drives is drawn for every
           `dagger_segment` seconds: the sampler with probability
           `dagger_beta`, else the network.  Without `policy_path` the
           sampler always drives.
"""

from __future__ import annotations

import math

import numpy as np

from .control_sampling import GoalDrivenController, SamplingBalanceController
from .policy_obs import Policy


class PolicyBalanceController(GoalDrivenController):

    def __init__(self, config):
        super().__init__(config)
        if not config.mpc.policy_path:
            raise ValueError("the 'policy' controller needs mpc.policy_path")
        self.policy = Policy.load(config.mpc.policy_path)
        self.period = float(config.mpc.sample_fb_period)
        self.reset()

    def reset(self):
        super().reset()
        self.by_teacher = False

    def _act(self, sim_time, s) -> bool:
        if sim_time < self._next_fb - 1e-9:
            return False
        self.u = self.policy(self.observation(s)) * self.u_max
        self._next_fb = sim_time + self.period
        return True


class DaggerController(SamplingBalanceController):

    def __init__(self, config):
        m = config.mpc
        self.policy = Policy.load(m.policy_path) if m.policy_path else None
        self.beta = float(m.dagger_beta) if self.policy is not None else 1.0
        self.segment = float(m.dagger_segment)
        super().__init__(config)
        self._draw = np.random.default_rng(int(np.random.randint(2 ** 31)))

    def reset(self):
        super().reset()
        self._next_draw = -math.inf

    def _act(self, sim_time, s) -> bool:
        if not super()._act(sim_time, s):
            return False
        if sim_time >= self._next_draw - 1e-9:
            self.by_teacher = bool(self._draw.random() < self.beta)
            self._next_draw = sim_time + self.segment
        if not self.by_teacher:
            self.u = self.policy(self.observation(s)) * self.u_max
        return True
