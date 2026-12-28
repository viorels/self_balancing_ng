#!/usr/bin/env python3
"""
Train the student network on recorded actions of the sampling controller.

The data are the .npz files `tools/run_headless.py --record DIR` writes
(sampling or dagger controller).  A row is one action: the network's
inputs (controllers/policy_obs.py) and the torques the sampler chose, as
fractions of their limits.  The network is an MLP with ELU layers and a
tanh on the output, trained with a Huber loss; a tenth of the runs is held
out, by run, to report the error on.

Usage:
    .venv/bin/python tools/train_policy.py DIR [DIR ...] --out policy.npz
        [--hidden 256,256,256] [--epochs 60] [--batch 4096] [--lr 1e-3]
        [--recompute] [--seed 0]

    --recompute   build the inputs again from the recorded simulator
                  states and each run's terrain, instead of using the ones
                  stored (after a change to policy_obs.observe)

Needs PyTorch (requirements-train.txt); the trained network is run with
numpy (controllers/policy_obs.Policy), so the simulation does not.

Prints the held-out error per epoch as RMS, in percent of the torque
limits, and at the end the same split by what the robot was doing.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from controllers.policy_obs import OBS_NAMES, Policy, observe  # noqa: E402


def recompute(z, meta):
    """The inputs of a run, built again from its recorded states."""
    from config import load_config
    from controllers.sampling_planner import PlannerModel
    cfg = load_config()
    for key, val in meta['terrain'].items():
        setattr(cfg.terrain, key, val)
    pm = PlannerModel(cfg, cfg.mpc.sample_model_dt or None)
    stand = cfg.robot.wheel_radius + cfg.robot.triplet_radius
    return observe(pm, z['state'], z['goal'], z['v_ref'], z['rest4'], stand,
                   cfg.mpc.sample_fall_time, cfg.mpc.sample_lead)


def load(dirs, again: bool):
    """Rows of every run: inputs, labels, the run each belongs to."""
    files = sorted(f for d in dirs for f in glob.glob(os.path.join(d, '*.npz')))
    if not files:
        raise SystemExit('no .npz files in ' + ', '.join(dirs))
    X, Y, run = [], [], []
    for i, f in enumerate(files):
        z = np.load(f)
        meta = json.loads(str(z['meta']))
        if not len(z['t']):
            continue
        obs = recompute(z, meta) if again else z['obs']
        if obs.shape[1] != len(OBS_NAMES):
            raise SystemExit(f'{f}: stored inputs do not match '
                             'policy_obs.observe; use --recompute')
        y = z['u_label'] / np.array(meta['u_max'])
        ok = np.isfinite(y).all(axis=1) & np.isfinite(obs).all(axis=1)
        X.append(obs[ok])
        Y.append(y[ok])
        run.append(np.full(int(ok.sum()), i))
    return np.concatenate(X), np.concatenate(Y), np.concatenate(run), files


def regime(X):
    """What the robot was doing in each row, from its inputs."""
    col = {n: X[:, i] for i, n in enumerate(OBS_NAMES)}
    near = np.minimum(col['ahead1_d'], col['behind1_d']) < 0.2
    out = np.where(col['rest4'] > 0.5, 'flat, 4WD asked', 'flat, 2WD asked')
    out = np.where(np.abs(col['slope']) > 0.02, 'on a ramp', out)
    return np.where(near, 'at an edge', out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('dirs', nargs='+')
    ap.add_argument('--out', required=True)
    ap.add_argument('--hidden', default='256,256,256')
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--batch', type=int, default=4096)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--recompute', action='store_true')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    try:
        import torch
        from torch import nn
    except ImportError:
        raise SystemExit('PyTorch is not installed: '
                         'pip install -r requirements-train.txt')

    X, Y, run, files = load(args.dirs, args.recompute)
    rng = np.random.default_rng(args.seed)
    runs = np.unique(run)
    held = rng.choice(runs, max(1, len(runs) // 10), replace=False)
    val = np.isin(run, held)
    if len(runs) < 2:
        val = rng.random(len(X)) < 0.1          # one run: hold out rows
    mean = X[~val].mean(axis=0)
    std = X[~val].std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    print(f'{len(files)} runs, {len(X)} actions '
          f'({len(X) / 100.0 / 60.0:.1f} min at 100 Hz); '
          f'{int(val.sum())} held out')

    torch.manual_seed(args.seed)
    sizes = [X.shape[1]] + [int(v) for v in args.hidden.split(',')] + [2]
    layers = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        layers.append(nn.Linear(a, b))
        if i < len(sizes) - 2:
            layers.append(nn.ELU())
    net = nn.Sequential(*layers, nn.Tanh())
    xt = torch.tensor((X[~val] - mean) / std, dtype=torch.float32)
    yt = torch.tensor(Y[~val], dtype=torch.float32)
    xv = torch.tensor((X[val] - mean) / std, dtype=torch.float32)
    yv = torch.tensor(Y[val], dtype=torch.float32)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    loss_fn = nn.HuberLoss(delta=0.1)

    def rms(x, y):
        with torch.no_grad():
            return (100.0 * torch.sqrt(((net(x) - y) ** 2).mean(dim=0))).tolist()

    for epoch in range(args.epochs):
        order = torch.randperm(len(xt))
        for i in range(0, len(xt), args.batch):
            idx = order[i:i + args.batch]
            opt.zero_grad()
            loss_fn(net(xt[idx]), yt[idx]).backward()
            opt.step()
        sched.step()
        if epoch % 5 == 4 or epoch == args.epochs - 1:
            tr, va = rms(xt, yt), rms(xv, yv)
            print(f'epoch {epoch + 1:3d}  train RMS u_d {tr[0]:.2f} % '
                  f'u_t {tr[1]:.2f} %   held out u_d {va[0]:.2f} % '
                  f'u_t {va[1]:.2f} %')

    lin = [m for m in net if isinstance(m, nn.Linear)]
    policy = Policy([m.weight.detach().numpy().T.astype(float) for m in lin],
                    [m.bias.detach().numpy().astype(float) for m in lin],
                    mean, std)
    policy.save(args.out)
    # The saved network, run the way the controller runs it.
    err = policy(X[val]) - Y[val]
    print(f'\nheld out, by what the robot was doing (RMS, % of the limits; '
          f'the labels\' own RMS in brackets):')
    kinds = regime(X[val])
    for kind in sorted(set(kinds)):
        m = kinds == kind
        e = 100.0 * np.sqrt((err[m] ** 2).mean(axis=0))
        y = 100.0 * np.sqrt((Y[val][m] ** 2).mean(axis=0))
        print(f'  {kind:16s} {int(m.sum()):7d} actions  u_d {e[0]:5.2f} '
              f'({y[0]:.1f})  u_t {e[1]:5.2f} ({y[1]:.1f})')
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
