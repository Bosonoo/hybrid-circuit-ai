"""Reading recorded strokes, turning them into reference paths, and scoring them."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def load_session(path):
    """Returns (settings, events) from a .jsonl session file."""
    lines = Path(path).read_text().splitlines()
    settings = json.loads(lines[0])["settings"]
    events = [json.loads(x) for x in lines[1:]]
    events = [e for e in events if "t" in e]
    return settings, events


def pen_down_path(events):
    """The longest stretch drawn with the button held, as (t, x, y) arrays."""
    best, cur = [], []
    for e in events:
        if e.get("down"):
            cur.append((e["t"], e["x"], e["y"]))
        else:
            if len(cur) > len(best):
                best = cur
            cur = []
    if len(cur) > len(best):
        best = cur
    a = np.array(best, dtype=float)
    return a[:, 0] - a[0, 0], a[:, 1], a[:, 2]


def resample(t, x, y, rate=100.0):
    """Even time steps, and the shape scaled to unit size around its centre."""
    tt = np.arange(0.0, t[-1], 1.0 / rate)
    xx, yy = np.interp(tt, t, x), np.interp(tt, t, y)
    cx, cy = (xx.max() + xx.min()) / 2, (yy.max() + yy.min()) / 2
    scale = max(xx.max() - xx.min(), yy.max() - yy.min()) / 2 or 1.0
    return tt, (xx - cx) / scale, (yy - cy) / scale


def score_circle(x, y):
    """Closure gap and radius spread, each as a % of the mean radius."""
    cx, cy = x.mean(), y.mean()
    r = np.hypot(x - cx, y - cy)
    mean_r = r.mean()
    gap = np.hypot(x[-1] - x[0], y[-1] - y[0])
    return dict(closure_gap_pct=float(gap / mean_r * 100),
                radius_spread_pct=float(r.std() / mean_r * 100),
                passed=bool(gap / mean_r <= 0.05 and r.std() / mean_r <= 0.10))


def _rdp(pts, eps):
    """Ramer-Douglas-Peucker simplification of an open polyline."""
    if len(pts) < 3:
        return pts
    a, b = pts[0], pts[-1]
    ab = b - a
    norm = np.hypot(*ab) or 1.0
    dist = np.abs(ab[0] * (pts[:, 1] - a[1]) - ab[1] * (pts[:, 0] - a[0])) / norm
    i = int(np.argmax(dist))
    if dist[i] > eps:
        return np.vstack([_rdp(pts[: i + 1], eps)[:-1], _rdp(pts[i:], eps)])
    return np.vstack([a, b])


def score_square(x, y, n_corners=4):
    """Corner angles and side ratio from a simplified outline of the path."""
    pts = np.stack([x, y], 1)
    size = max(np.ptp(x), np.ptp(y)) or 1.0
    far = int(np.argmax(np.hypot(x - x[0], y - y[0])))      # split the loop in two halves
    eps = 0.05 * size
    poly = np.vstack([_rdp(pts[: far + 1], eps)[:-1], _rdp(pts[far:], eps)])
    if np.hypot(*(poly[-1] - poly[0])) < 0.1 * size:
        poly = poly[:-1]                                      # closed: drop the repeated start
    if len(poly) != n_corners:
        return dict(passed=False, corners_found=int(len(poly)))
    sides = np.linalg.norm(np.roll(poly, -1, 0) - poly, axis=1)
    v1 = np.roll(poly, 1, 0) - poly
    v2 = np.roll(poly, -1, 0) - poly
    cosang = (v1 * v2).sum(1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1))
    ang = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
    ok = bool(np.all(np.abs(ang - 90) <= 10) and sides.max() / sides.min() <= 1.10)
    return dict(corner_angles=ang.round(1).tolist(), side_ratio=round(float(sides.max() / sides.min()), 3), passed=ok)


if __name__ == "__main__":
    th = np.linspace(0, 2 * np.pi, 200)
    print("perfect circle:", score_circle(np.cos(th), np.sin(th)))
    sq = np.concatenate([np.stack([np.linspace(-1, 1, 50), -np.ones(50)], 1),
                         np.stack([np.ones(50), np.linspace(-1, 1, 50)], 1),
                         np.stack([np.linspace(1, -1, 50), np.ones(50)], 1),
                         np.stack([-np.ones(50), np.linspace(1, -1, 50)], 1)])
    print("perfect square:", score_square(sq[:, 0], sq[:, 1]))
