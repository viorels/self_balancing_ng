"""
The student's inputs and the student itself: a small network that is
given what the sampling controller is given and returns the torques it
would apply (control_policy.py runs it, tools/train_policy.py trains it).

Inputs (`observe`), all planar, relative to the robot and bounded:

  theta, theta_dot      body pitch and its rate
  d_dot                 forward speed of the hub (both in the robot's own
                        vertical plane, whichever way it has turned)
  sin 3c, cos 3c        the cluster's rotation (it repeats every 120 deg)
  c_dot                 and its rate
  above                 hub height over the ground under it, less the
                        standing height on one wheel pair
  to_goal               the goal less the centre of mass (the controller
                        keeps it within `sample_lead`)
  v_ref                 the speed asked
  rest4                 1 if resting on two wheel pairs is asked, else 0
  ahead1, ahead2        the next two edges ahead (risers and drops): the
                        distance from the hub, clipped at `EDGE_FAR`, and
                        the height change; (EDGE_FAR, 0) when there is none
  behind1, behind2      the same for the two edges behind
  slope, slope_goal     slope of the ground under the hub and at the goal,
                        without the edges

With `mpc.sample_split` the two clusters can turn opposite ways, and the
network has a third output: above 0.5 it starts that move (the move
itself is a fixed ramp, GoalDrivenController).  `sin 3c, cos 3c` are then
the left cluster's, and three inputs are added (`SPLIT_NAMES`):

  sin 6psi, cos 6psi    psi: half the left/right hub difference; a
                        difference of 120 deg is the same stance again
  psi_dot               and its rate

They come from the simulator's true state and the configured terrain, as
the sampling controller's do.
"""

from __future__ import annotations

import numpy as np

EDGE_FAR = 1.0
OBS_NAMES = ('theta', 'theta_dot', 'd_dot', 'sin3c', 'cos3c', 'c_dot',
             'above', 'to_goal', 'v_ref', 'rest4',
             'ahead1_d', 'ahead1_dz', 'ahead2_d', 'ahead2_dz',
             'behind1_d', 'behind1_dz', 'behind2_d', 'behind2_dz',
             'slope', 'slope_goal')
SPLIT_NAMES = ('sin6psi', 'cos6psi', 'psi_dot')


def obs_names(split: bool):
    """The inputs `observe` gives, by name."""
    return OBS_NAMES + SPLIT_NAMES if split else OBS_NAMES


def _edges(pm, d, sign: float):
    """The two nearest edges on one side of d (sign +1 ahead, -1 behind):
    distances (..., 2) and height changes (..., 2)."""
    e = pm.edges
    pos = np.concatenate([e[:, 0], [np.inf, np.inf]]) if sign > 0.0 \
        else np.concatenate([e[:, 0], [-np.inf, -np.inf]])
    dz = np.concatenate([e[:, 1], [0.0, 0.0]])
    off = sign * (pos - d[..., None])
    off = np.where(off >= 0.0, off, np.inf)
    idx = np.argsort(off, axis=-1)[..., :2]
    dist = np.take_along_axis(off, idx, axis=-1)
    far = dist >= EDGE_FAR
    return np.where(far, EDGE_FAR, dist), np.where(far, 0.0, dz[idx])


def observe(pm, states, goal, v_ref, rest4, stand: float, fall_time: float,
            lead: float):
    """Inputs (..., len(obs_names(pm.split))) for full physics states
    (..., nstate) and, for each, the goal position, the speed asked and
    the stance asked."""
    f = pm.features(states)
    b = pm.balance(f, fall_time)
    d = np.asarray(f['d'], float)
    goal = np.broadcast_to(np.asarray(goal, float), d.shape)

    def sloped(x):
        return pm.ground(x) - pm.stepped(x)

    def slope(x):
        return (sloped(x + 0.02) - sloped(x - 0.02)) / 0.04

    a_d, a_z = _edges(pm, d, 1.0)
    b_d, b_z = _edges(pm, d, -1.0)
    ones = np.ones(d.shape)
    c = f['c'] + f['psi'] if pm.split else f['c']
    more = [np.sin(6.0 * f['psi']), np.cos(6.0 * f['psi']),
            f['psi_dot']] if pm.split else []
    return np.stack([
        f['theta'], f['theta_dot'], f['d_dot'],
        np.sin(3.0 * c), np.cos(3.0 * c), f['c_dot'],
        f['z'] - pm.ground(d) - stand,
        np.clip(goal - b['com'], -lead, lead),
        v_ref * ones, np.asarray(rest4, float) * ones,
        a_d[..., 0], a_z[..., 0], a_d[..., 1], a_z[..., 1],
        b_d[..., 0], b_z[..., 0], b_d[..., 1], b_z[..., 1],
        slope(d), slope(goal)] + more, axis=-1)


class Policy:
    """The network, run with numpy: inputs standardised, ELU layers, a
    tanh on the output, which is the torques as fractions of their
    limits."""

    def __init__(self, weights, biases, mean, std, names=OBS_NAMES,
                 anchor: bool = False):
        self.W = [np.asarray(w, float) for w in weights]
        self.b = [np.asarray(v, float) for v in biases]
        self.mean = np.asarray(mean, float)
        self.std = np.asarray(std, float)
        self.names = tuple(names)
        # Trained with `mpc.sample_split`: three more inputs, one more
        # output.
        self.split = self.names == obs_names(True)
        # Trained on runs with `mpc.sample_edge_anchor` (goal logic).
        self.anchor = bool(anchor)

    @classmethod
    def load(cls, path: str) -> 'Policy':
        z = np.load(path)
        n = int(z['layers'])
        names = tuple(str(v) for v in z['obs_names'])
        if names not in (obs_names(False), obs_names(True)):
            raise ValueError(f'{path} was trained on other inputs than '
                             'policy_obs.observe gives')
        return cls([z[f'W{i}'] for i in range(n)],
                   [z[f'b{i}'] for i in range(n)], z['obs_mean'],
                   z['obs_std'], names,
                   bool(z['anchor']) if 'anchor' in z.files else False)

    def save(self, path: str) -> None:
        arrays = {f'W{i}': w for i, w in enumerate(self.W)}
        arrays.update({f'b{i}': v for i, v in enumerate(self.b)})
        np.savez(path, layers=len(self.W), obs_names=np.array(self.names),
                 obs_mean=self.mean, obs_std=self.std, anchor=self.anchor,
                 **arrays)

    def __call__(self, obs):
        x = (np.asarray(obs, float) - self.mean) / self.std
        last = len(self.W) - 1
        for i, (w, v) in enumerate(zip(self.W, self.b)):
            x = x @ w + v
            if i < last:
                x = np.where(x > 0.0, x, np.expm1(np.minimum(x, 0.0)))
        return np.tanh(x)
