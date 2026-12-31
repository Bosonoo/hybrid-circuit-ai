"""SCOREFIELD. Reconstruct a lower certificate by a different cover search."""
from itertools import product
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scorefield_math as core


def copositive(m):
    """Exact on a real symmetric 3 by 3 form. Restrict to the unit simplex."""
    assert all(t == m[j][i] for i, row in enumerate(m) for j, t in enumerate(row))
    if any(m[i][i] < 0 for i in range(3)):
        return False
    for i, j in ((0, 1), (0, 2), (1, 2)):
        if m[i][j] < 0 and m[i][i]*m[j][j] < m[i][j]**2:
            return False
    # A negative interior minimum with no negative edge value needs
    # a positive definite tangential Hessian. A flat direction would
    # reach the boundary with unchanged value.
    c = m[2][2]
    p, q = m[0][2]-c, m[1][2]-c
    a = m[0][0]-2*p-c
    b = m[0][1]-p-q-c
    d = m[1][1]-2*q-c
    det = a*d-b*b
    if a <= 0 or det <= 0:
        return True
    x, y = b*q-p*d, b*p-q*a
    if x > 0 and y > 0 and x+y < det:
        return c*det + p*x+q*y >= 0
    return True


def scalar(x, y):
    return sum(u*v for u, v in zip(x, y, strict=True))


def matrix_vector(a, v):
    return tuple(scalar(row, v) for row in a)


def vertex(geo, v):
    z = geo.node(v)
    assert all(u*w == t*r for u, t in zip(z.v, v, strict=True)
               for r, w in zip(z.v, v, strict=True))
    assert scalar(z.v, v) > 0 and z.d > 0 and min(z.u) >= 0
    # The integer representative d H z.v is a positive multiple of H v.
    y = tuple(x*z.d for x in z.v)
    mx, a = matrix_vector(geo.m, z.u), matrix_vector(geo.a, y)
    assert all(w+t >= 0 and (w+t)*q == 0 for w, t, q in zip(mx, a, z.u, strict=True))
    return y, z.u, mx, a, matrix_vector(geo.g, y)


def coefficients(x, y, lower):
    # Direct bilinearization of -2 q^T A c - q^T M q.
    numerator = -(scalar(x[1], y[3])+scalar(y[1], x[3])+scalar(x[1], y[2]))
    return numerator*core.GRID-lower*scalar(x[0], y[4])


def audit(geo, row, meter=None):
    lo, hi, n = (int(row[k]) for k in ("lower", "upper", "splits"))
    assert 0 <= lo <= hi <= core.GRID and 0 <= n <= core.LIMIT
    assert int(row["met"]) == int(hi-lo <= core.STOP)
    cv = tuple(int(row[k]) for k in "abc")
    x, u, mu, _, gx = vertex(geo, cv)
    assert (hi-1)*scalar(x, gx) < core.GRID*scalar(u, mu) <= hi*scalar(x, gx)
    if not lo:
        return 0  # Nonnegative squared distance requires no dual interpolation.
    size = 0
    cache = {}
    def ray(v):
        key = core.primitive(v)
        if key not in cache:
            cache[key] = vertex(geo, v)
        return cache[key]
    def visit(face):
        nonlocal size
        nodes = [ray(a) for a in face]
        mat = [[coefficients(i, j, lo) for j in nodes] for i in nodes]
        if copositive(mat):
            return
        size += 1
        if meter is not None and size % 32 == 0:
            meter()
        assert size <= n
        corners = []
        for j in range(3):
            o, a, b = face[j], face[(j+1)%3], face[(j+2)%3]
            u = tuple(o[k]+a[k] for k in range(3))
            v = tuple(o[k]+b[k] for k in range(3))
            corners.append(u)
            visit((u, v, tuple(2*q for q in o)))
        visit(corners)
    scale = [geo.g[j][j].bit_length() for j in range(3)]
    for direction in product([-1, 1], repeat=3):
        visit(tuple(tuple(direction[i]*2**((max(scale)-scale[i])//2) if j == i else 0
                          for j in range(3)) for i in range(3)))
    return size


if __name__ == "__main__":
    from scorefield import cli
    cli(check=audit)
