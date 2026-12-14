"""D1 demonstrations. This module is not used by the model."""
import math
import numpy as np

KINDS = ("line", "arc", "ring", "corner", "square", "triangle", "zigzag")
SPAN = np.array([(16, 48), (8, 20), (8, 20), (12, 30), (12, 28), (14, 30), (8, 16)])
PHRASES = ("Draw {a} {v}.", "Paint {a} {v}.", "Please draw {a} {v}.", "Draw me {a} {v}.",
           "Can you draw {a} {v}?", "Make {a} {v} for me.", "I want you to draw {a} {v}.",
           "Draw the {v} now.", "Will you paint {a} {v}?", "Please sketch {a} {v}.")
RESERVED = ("Could you draw me {a} {v} please?", "Draw {a} {v} for me.",
            "I would like you to paint {a} {v}.", "Please make {a} {v}.",
            "Can you sketch the {v} now?", "Make me {a} {v} please.")
ACK = "Okay."
WAIT, SEGMENTS, EXTRA = 36, 64, 11
T = WAIT + SEGMENTS + 1 + EXTRA


def sentence(pattern, index):
    value = KINDS[index]
    return pattern.format(v=value, a="an" if value[0] in "aeiou" else "a")


def reserved(a):
    """Eight sectors, hold out two (including the default zero orientation)."""
    return np.isin(np.floor((a+np.pi/8.) / (np.pi/4)).astype(np.int64) % 8, (0, 5))


def plane(s, a, sign):
    u = np.stack([np.cos(a), np.sin(a)], -1)
    v = np.stack([-np.sin(a), np.cos(a)], -1)
    return s[:, None, None] * np.stack((u, sign[:, None]*v), 1)


def samples(pts, n):
    lengths = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate(([0.], np.cumsum(lengths)))
    return np.stack([np.interp(np.linspace(0, cum[-1], n), cum, col) for col in pts.T], axis=1)


def curves():
    """Normalized demonstration paths sampled uniformly in arc length.
    Circular strokes use smooth arcs. CH3 uses chords of at most about two pixels.
    """
    n = SEGMENTS+1
    def arc(f):
        a = np.linspace(0, f, n)
        return np.stack((np.cos(a)-1., np.sin(a)), -1)
    def poly(xy):
        return samples(np.array(xy, dtype=np.float64), n)
    a, b = math.cos(math.radians(55)), math.sin(math.radians(55))
    q = np.array([[-math.sqrt(3.)/2., .5], [-math.sqrt(3.)/2., -.5]])
    return np.stack([poly([[0, 0], [1, 0]]), arc(np.pi), arc(np.deg2rad(330)),
                     poly([[0, 0], [1, 0], [1, 1]]), poly([[0, 0], [1, 0], [1, 1], [0, 1], [0, .25]]),
                     poly([[0, 0], q[0], q[1], q[1]*.15]),
                     poly([[0, 0], [a, b], [2*a, 0], [3*a, b], [4*a, 0]])])


def demonstration(rng, curves, index):
    """Generate target actions under perturbed proprioception. No path goes to a model input."""
    n = len(index)
    lo, hi = SPAN[index].T
    angle = rng.uniform(0., 2*np.pi, size=n)
    missing = reserved(angle)
    while missing.any():
        angle[missing] = rng.uniform(0., 2*np.pi, size=missing.sum())
        missing = reserved(angle)
    basis = plane(rng.uniform(lo, hi), angle, rng.choice([-1., 1.], n))
    line = curves[index] @ basis
    a, b = line.min(1), line.max(1)
    zero = rng.uniform(8.-a, 119.-b)
    absolute = line + zero[:, None]
    start = rng.uniform(1, 126, size=(n, 2))
    # Demonstrate approach at up to six pixels per tick, then trace, then lift.
    wanted = np.pad(absolute, ((0, 0), (WAIT, EXTRA), (0, 0)), mode="edge")
    pos = np.concatenate((np.broadcast_to(start[:, None], (n, WAIT+1, 2)),
                          wanted[:, WAIT:-1]), axis=1).copy()
    length = np.linalg.norm(start-zero, axis=-1)
    ray = (start-zero) / np.maximum(.0001, length[:, None])
    far = np.maximum(0., length[:, None] - 6*np.arange(WAIT+1))
    pos[:, :WAIT+1] = zero[:, None] + far[:, :, None] * ray[:, None]
    pos += rng.normal(0., .20, size=pos.shape)
    pos += rng.normal(0., 1., size=pos.shape) * (rng.random((n, T, 1)) < .055)
    pos = pos.clip(1.,126.)
    err = wanted-pos
    length = np.linalg.norm(err, axis=-1)
    target = err / np.maximum(1., length[..., None]/6.)
    pen = np.broadcast_to((np.arange(T)>=WAIT) & (np.arange(T)<T-EXTRA), (n,T))
    move = np.where(pen, length>.13, length>.34)
    move[:, -EXTRA:] = False
    target *= move[..., None]
    # Only the requested geometry, not the wished path, goes to the agent.
    # Match the uncertainty in its sight of the origin during practice.
    origin = zero + rng.normal(0., .30, size=zero.shape)
    return tuple(z.astype(np.float32) for z in (origin, basis, pos, move, target, pen))
