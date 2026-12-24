"""FLYLOOP. Artificial coloured lights and distractors, with opposite-goal twins.

Observations are [x,y,light0..light3,seconds/0.02]. No scores or desired
states enter this tensor. Each batch index is an independent episode.
"""
import math
import numpy as np
import torch

TASKS = ("hold", "replace", "pause", "cancel")
SCHEDULES = ("new", "long", "fast", "slow", "dense", "jitter")
SAMPLES = 64


def decks(seed, step=None, schedule="new", groups=None):
    """Practice uses new trials at each numbered step. Examination is shared across fits."""
    practice = step is not None
    assert schedule in SCHEDULES and (not practice or schedule == "new")
    rng = np.random.default_rng(540173 + (770101*seed + step if practice else 0))
    groups = groups or (4 if practice else SAMPLES)
    n = groups * 8
    task = np.repeat(np.arange(4), 2*groups)
    mult = 2 if schedule == "dense" else 1
    span = (4, 4, 4, 48 if schedule == "long" else 8, 4)
    a, b, c, d, end = np.cumsum(span)*mult
    step20 = {"fast": .5, "slow": 2., "dense": .5}.get(schedule, 1.)
    dt = np.full((end, n//2), step20)
    if schedule == "jitter":
        off = rng.choice([-.5, .5], (end//2, n//2))
        dt[::2] += off
        dt[1::2] -= off
    time = np.vstack((np.zeros(n//2), np.cumsum(dt, 0)[:-1]))
    # Opposite movements never announce opposite labels in the common delay.
    # Vary velocity and start independently of cue and required activity.
    phase = rng.uniform(0, 2*math.pi, n//2)
    direction = rng.choice([-1, 1], n//2)
    omega = rng.uniform(.18, .56, n//2)*direction
    distract = phase + time*omega
    if not practice:
        distract += .67*np.sin(.47*time)
    ordinal = (rng.integers(0, 12, n//2) if practice else
               np.tile(np.arange(groups) % 12, 4))
    opposite = rng.integers(0, 2, n//2)
    slot = (ordinal.repeat(2) + 12*((np.arange(n) % 2) ^ opposite.repeat(2)))
    goal = (slot + (0 if practice else .5)) * math.pi/12.
    change = rng.choice([-1., 1.], n//2).repeat(2)*math.pi/2.
    replaced = goal + change*(task == 1)
    light = np.ones((end, n), dtype=int)
    light[:a] = 0
    light[b:c, task == 1] = 0
    light[c:d, task == 2] = 2
    light[b:c, task == 3] = 3
    angle = distract.repeat(2, axis=1)
    angle[:a] = goal
    angle[b:c, task == 1] = replaced[task == 1]
    def unit(x):
        return np.stack([np.cos(x), np.sin(x)], -1)
    obs = np.concatenate((unit(angle), np.eye(4)[light], dt.repeat(2, axis=1)[..., None]), -1)
    wanted = np.broadcast_to(unit(goal), (end, n, 2)).copy()
    wanted[b:] = unit(replaced)
    wanted[b:, task == 3] = 0
    wanted[c:d, task == 2] = 0
    x, y = [torch.tensor(z, dtype=torch.float32) for z in (obs, wanted)]
    return x, y, dict(bounds=[int(z) for z in (a,b,c,d,end)], slot=slot.tolist(),
                      task=task.tolist(), groups=groups, ms=int(20*dt[:,0].sum()))


def verify():
    decks_seen = []
    for name in SCHEDULES:
        x, y, meta = decks(1, schedule=name)
        a,b,c,d,t = meta["bounds"]
        side = 2*SAMPLES
        assert x.shape == (t, 4*side, 7)
        assert (x[...,2:6].sum(-1) == 1).all()
        assert not (x[...,6] <= 0).any()
        assert torch.equal(x[c:,::2], x[c:,1::2])
        assert torch.equal(x[a:,:side:2],x[a:,1:side:2])
        assert torch.allclose(y[:,::2],-y[:,1::2],atol=1e-6)
        assert (y[b:,3*side:] == 0).all()
        assert (y[c:d,2*side:3*side] == 0).all()
        assert torch.equal(x[:a,:,:2],y[:a])
        assert torch.equal(x[b:c,side:2*side,:2],y[b:c,side:2*side])
        assert torch.allclose(x[b,side:2*side,:2].mul(y[0,side:2*side]).sum(-1),
                              torch.zeros(side),atol=1e-6)
        assert torch.allclose(x[...,6].sum(0)*20, torch.full((4*side,),float(meta["ms"])))
        decks_seen.append((name, t, meta["ms"]))
    v = decks(1)
    u = decks(1,schedule="dense")
    assert torch.equal(u[0][::2,:,:6],v[0][:,:,:6])
    assert torch.equal(u[1][::2],v[1])
    # The exam angles lie strictly between two training lattice sites.
    assert (v[0][0,:,:2] @ decks(2,7)[0][0,:,:2].T).abs().max().item() < .993
    return decks_seen
