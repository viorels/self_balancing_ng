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
        [--recompute] [--legacy DIR ...] [--waiting DIR ...] [--seed 0]
        [--pending DIR ...] [--keep-floor]

    --recompute   build the inputs again from the recorded simulator
                  states and each run's terrain, instead of using the ones
                  stored (after a change to policy_obs.observe)
    --legacy      which of the directories were recorded before 29
                  December 2026, by a sampler that read its pitch along the
                  track whichever way it had turned and that put off a
                  change of stance at rest (mpc.sample_w_stance).  Two
                  kinds of their rows are left out (`stale_rows`): where
                  the robot had turned, and where it waited: on open floor,
                  not in the stance asked and not in it 0.8 s later
    --waiting     directories of which only the waiting rows are left out
                  (recorded with the heading read right, and a sampler that
                  still put off coming down from one wheel pair)

    --pending     directories of which every row of a change of stance
                  still to come on open floor is left out, however soon it
                  came: for runs recorded without `mpc.sample_split` when
                  training with runs recorded with it, whose sampler
                  changes stance another way

    --boost W     with `mpc.sample_split`: rows where a split move is on
                  count W times in the loss (default 20; they are a few
                  in a thousand)

    --keep-floor  keep the open-floor rows of runs recorded without the
                  linear law (see below)

If any run was recorded with `mpc.sample_nominal=on` (the sampler hands
open floor to the linear law, which is calm), the other runs keep only
the rows that teacher leaves to the sampler: within 0.4 m of an edge
(0.8 m of a drop when resting on two wheel pairs), or not in the stance
asked (`law_rows`).  Their other rows are the old
teacher's restless answer to a question the law now answers.

If any run was recorded with `mpc.sample_split` (three labels a row), the
network is trained for it: the inputs of policy_obs.obs_names(True) and a
third output, 1 where the sampler has a split move on or would start one,
else 0.  Runs recorded without it are then brought along: their inputs
are built again from the recorded states, and their third label is 0.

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

from controllers.policy_obs import (OBS_NAMES, Policy, obs_names,  # noqa: E402
                                    observe)


def recompute(z, meta, split: bool = False):
    """The inputs of a run, built again from its recorded states (those
    of `mpc.sample_split` with `split`)."""
    from config import load_config
    from controllers.sampling_planner import PlannerModel
    cfg = load_config()
    for key, val in meta['terrain'].items():
        setattr(cfg.terrain, key, val)
    cfg.mpc.sample_split = split
    pm = PlannerModel(cfg, cfg.mpc.sample_model_dt or None)
    stand = cfg.robot.wheel_radius + cfg.robot.triplet_radius
    return observe(pm, z['state'], z['goal'], z['v_ref'], z['rest4'], stand,
                   cfg.mpc.sample_fall_time, cfg.mpc.sample_lead)


TURNED = 0.1        # rad: a legacy row past this heading is left out
RISE_TIME = 0.8     # s: a legacy row that waits longer for the rise, too
RISE_CLEAR = 0.4    # m to the nearest edge: open floor (mpc.sample_lead)
DROP_CLEAR = 0.8    # m to a drop, resting on two pairs (sample_nominal_drop)


def stale_rows(z, obs, turned_too: bool, rise_time: float = RISE_TIME):
    """Rows of a run recorded before the heading and stance fixes that are
    still good labels, and how many each rule leaves out.

    Turned: the old sampler read pitch and speed along the track, so past
    a small heading its torques answer a state it misread.
    Waiting: on open floor and not in the stance asked, the old sampler
    mostly did nothing (resting on two wheel pairs until the robot
    happened to move, or balanced upright on one); those rows say "stay"
    where the answer is "change".  The rows of a change that did come
    (done within `rise_time`) are kept; with 0 none is, which leaves out
    every row of a change of stance on open floor until it is done."""
    col = {n: obs[:, i] for i, n in enumerate(OBS_NAMES)}
    turned = np.zeros(len(obs), bool)
    if turned_too:
        w, x, y, zq = z['state'][:, 4:8].T      # [time, x, y, z, quaternion]
        yaw = np.arctan2(-2.0 * (x * y - w * zq),
                         1.0 - 2.0 * (x * x + zq * zq))
        turned = np.abs(yaw) > TURNED
    t = z['t']
    up = col['above'] > -0.03                   # on one wheel pair
    asked_up = col['rest4'] < 0.5
    wrong = (up != asked_up) & (
        np.minimum(col['ahead1_d'], col['behind1_d']) > RISE_CLEAR)
    # Time of the next row in the stance asked, from every row.
    nxt = np.full(len(t), np.inf)
    last = np.inf
    for i in range(len(t) - 1, -1, -1):
        if up[i] == asked_up[i]:
            last = t[i]
        nxt[i] = last
    waiting = wrong & (nxt - t > rise_time)
    return ~(turned | waiting), int(turned.sum()), int((waiting & ~turned).sum())


def with_law(meta) -> bool:
    """Was this run recorded with `mpc.sample_nominal=on`?"""
    return meta.get('nominal') == 'on' or any(
        s.replace(' ', '') == 'mpc.sample_nominal=on'
        for s in meta.get('sets', ()))


def law_rows(obs):
    """Rows where the linear law is on offer (control_sampling, `law_ok`):
    open floor and the stance asked."""
    col = {n: obs[:, i] for i, n in enumerate(OBS_NAMES)}
    up = col['above'] > -0.03                   # on one wheel pair
    asked_up = col['rest4'] < 0.5
    # Resting on two pairs it is withheld further from an edge the robot
    # is on the high side of (height changes are those met driving forward).
    drop = np.zeros(len(obs), bool)
    for k in ('1', '2'):
        drop |= (col['ahead' + k + '_d'] < DROP_CLEAR) & (col['ahead' + k + '_dz'] < 0.0)
        drop |= (col['behind' + k + '_d'] < DROP_CLEAR) & (col['behind' + k + '_dz'] > 0.0)
    return (up == asked_up) & ~(drop & ~up) & (
        np.minimum(col['ahead1_d'], col['behind1_d']) > RISE_CLEAR)


def load(dirs, again: bool, legacy=(), waiting=(), pending=(),
         keep_floor: bool = False):
    """Rows of every run: inputs, labels, the run each belongs to; and
    whether they are those of `mpc.sample_split`."""
    files = sorted(f for d in dirs for f in glob.glob(os.path.join(d, '*.npz')))
    if not files:
        raise SystemExit('no .npz files in ' + ', '.join(dirs))
    old = {os.path.abspath(d) for d in legacy}
    wait = {os.path.abspath(d) for d in waiting}
    pend = {os.path.abspath(d) for d in pending}
    unknown = (old | wait | pend) - {os.path.abspath(d) for d in dirs}
    if unknown:
        raise SystemExit('--legacy, --waiting, --pending: not among the '
                         'directories: ' + ', '.join(sorted(unknown)))
    # One run with three torques a row makes it a network for the split.
    metas = [json.loads(str(np.load(f)['meta'])) for f in files]
    split = any(len(m['u_max']) == 3 for m in metas)
    names = obs_names(split)
    calm = [with_law(m) for m in metas]
    floor = any(calm) and not keep_floor
    X, Y, run = [], [], []
    n_turned = n_waiting = n_brought = n_floor = 0
    for i, (f, meta) in enumerate(zip(files, metas)):
        z = np.load(f)
        if not len(z['t']):
            continue
        u_max = np.array(meta['u_max'])
        label = z['u_label']
        bring = split and len(u_max) == 2      # recorded without the split
        if again or bring:
            obs = recompute(z, meta, split)
            if bring:
                label = np.column_stack([label, np.zeros(len(label))])
                u_max = np.append(u_max, 1.0)
                n_brought += 1
        else:
            obs = z['obs']
        if obs.shape[1] != len(names):
            raise SystemExit(f'{f}: stored inputs do not match '
                             'policy_obs.observe; use --recompute')
        y = label / u_max
        ok = np.isfinite(y).all(axis=1) & np.isfinite(obs).all(axis=1)
        where = os.path.abspath(os.path.dirname(f))
        if where in old or where in wait or where in pend:
            keep, a, b = stale_rows(z, obs, where in old,
                                    0.0 if where in pend else RISE_TIME)
            ok &= keep
            n_turned += a
            n_waiting += b
        if floor and not calm[i]:
            gone = ok & law_rows(obs)
            n_floor += int(gone.sum())
            ok &= ~gone
        X.append(obs[ok])
        Y.append(y[ok])
        run.append(np.full(int(ok.sum()), i))
    if split:
        print(f'trained for mpc.sample_split; {n_brought} runs recorded '
              'without it brought along')
    if old or wait or pend:
        print(f'stale rows left out: {n_turned} turned, {n_waiting} '
              'waiting for a change of stance')
    if any(calm):
        print(f'{sum(calm)} runs recorded with the linear law; open-floor '
              f'rows of the other runs left out: {n_floor}')
    return (np.concatenate(X), np.concatenate(Y), np.concatenate(run), files,
            split)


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
    ap.add_argument('--legacy', nargs='*', default=[], metavar='DIR')
    ap.add_argument('--waiting', nargs='*', default=[], metavar='DIR')
    ap.add_argument('--pending', nargs='*', default=[], metavar='DIR')
    ap.add_argument('--boost', type=float, default=20.0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--keep-floor', action='store_true')
    args = ap.parse_args()

    try:
        import torch
        from torch import nn
    except ImportError:
        raise SystemExit('PyTorch is not installed: '
                         'pip install -r requirements-train.txt')

    X, Y, run, files, split = load(args.dirs, args.recompute, args.legacy,
                                   args.waiting, args.pending,
                                   args.keep_floor)
    # The goal logic of the runs (`mpc.sample_edge_anchor`) goes with the
    # network: the controller runs it with the same.
    anchor = any(json.loads(str(np.load(f)['meta'])).get('anchor')
                 for f in files)
    if anchor:
        print('trained for mpc.sample_edge_anchor')
    out_names = ('u_d', 'u_t', 'split')[:Y.shape[1]]
    # Rows where a split move is on are few: they count more.
    W = np.where(Y[:, 2] > 0.5, args.boost, 1.0) if split \
        else np.ones(len(Y))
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
    sizes = [X.shape[1]] + [int(v) for v in args.hidden.split(',')] \
        + [Y.shape[1]]
    layers = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        layers.append(nn.Linear(a, b))
        if i < len(sizes) - 2:
            layers.append(nn.ELU())
    net = nn.Sequential(*layers, nn.Tanh())
    xt = torch.tensor((X[~val] - mean) / std, dtype=torch.float32)
    yt = torch.tensor(Y[~val], dtype=torch.float32)
    wt = torch.tensor(W[~val], dtype=torch.float32)[:, None]
    xv = torch.tensor((X[val] - mean) / std, dtype=torch.float32)
    yv = torch.tensor(Y[val], dtype=torch.float32)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    loss_fn = nn.HuberLoss(delta=0.1, reduction='none')

    def rms(x, y):
        with torch.no_grad():
            return (100.0 * torch.sqrt(((net(x) - y) ** 2).mean(dim=0))).tolist()

    for epoch in range(args.epochs):
        order = torch.randperm(len(xt))
        for i in range(0, len(xt), args.batch):
            idx = order[i:i + args.batch]
            opt.zero_grad()
            (wt[idx] * loss_fn(net(xt[idx]), yt[idx])).mean().backward()
            opt.step()
        sched.step()
        if epoch % 5 == 4 or epoch == args.epochs - 1:
            tr, va = rms(xt, yt), rms(xv, yv)

            def line(v):
                return ' '.join(f'{n} {e:.2f} %' for n, e in zip(out_names, v))
            print(f'epoch {epoch + 1:3d}  train RMS {line(tr)}   '
                  f'held out {line(va)}')

    lin = [m for m in net if isinstance(m, nn.Linear)]
    policy = Policy([m.weight.detach().numpy().T.astype(float) for m in lin],
                    [m.bias.detach().numpy().astype(float) for m in lin],
                    mean, std, obs_names(split), anchor)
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
        print(f'  {kind:16s} {int(m.sum()):7d} actions  ' + '  '.join(
            f'{n} {a:5.2f} ({b:.1f})' for n, a, b in zip(out_names, e, y)))
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
