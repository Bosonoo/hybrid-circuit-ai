"""BRIDGECODE. Recover and challenge the correspondence on practice rows alone."""
from collections import Counter, defaultdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inkrelay_bounds as bound
import inkrelay_count as route
import replyseal_width as cover

N = 23
R = range(N)
ROT = [(i-1) % N for i in R]
ID = list(R)


def matrix(data, table):
    """Never look up a destination for a route outside the supplied table."""
    m = [[0]*N for _ in R]
    for s, w in data:
        assert s in R and len(w) == N
        for i in R:
            if (i, s) in table:
                expected = table[i, s]
                for d, y in enumerate(w):
                    m[i][d] += y == expected
    return m


def part_table(name):
    assert name in route.SPLITS
    return {(i, s): z for i, s, z in route.ROUTES[route.SPLITS.index(name)]}


def value(m, p):
    assert sorted(p) == list(range(len(m)))
    return sum(row[d] for row, d in zip(m, p, strict=True))


def challenge(m, omit, d):
    """Shift all values up. A full matching losing one shift cannot win."""
    n = len(m)
    assert n >= 2 and omit in range(n) and d in range(n)
    penalty = 1 + sum(max(row) for row in m)
    cost = [[x + penalty for x in row] for row in m]
    cost[omit][d] = 0
    return cost, n*penalty


def verify(m, cert, alternatives):
    top = bound.verify(m, cert)
    orig = cert[1]
    assert len(orig) >= 2 and len(alternatives) == len(orig)
    other = []
    for j, witness in enumerate(alternatives):
        a, offset = challenge(m, j, orig[j])
        v = bound.verify(a, witness) - offset
        assert witness[1][j] != orig[j] and v == value(m, witness[1]) <= top
        other.append(v)
    return top - max(other)


def identify(m):
    cert = bound.assignment(m)
    rivals = [bound.assignment(challenge(m, i, d)[0]) for i, d in enumerate(cert[1])]
    return cert, rivals, verify(m, cert, rivals)


def split(data, selected, planted):
    summary = {}
    for k, count in zip(route.SPLITS, (3254, 1234, 1722), strict=True):
        table = part_table(k)
        n = Counter(i for s, _ in data for i in R if (i, s) in table)
        assert sum(n.values()) == count and len(n) == N
        m = matrix(data, table)
        summary[k] = dict(total=count, direct=value(m, ID), planted=value(m, planted),
                          selected=value(m, selected))
    return summary


def widths(data, g, method):
    """One 80% graph per predeclared reliability statistic."""
    assert len(data) == len(g) == 270
    service, first = defaultdict(list), defaultdict(list)
    for j, (s, _) in enumerate(data):
        service[s].append(j)
        first[g[j]].append(j)
    many = [q for q in first.values() if len(q) >= 2]
    assert len(first) == 100 and len(many) == 74 and len(service) == 21
    assert all(len(a) == len({data[j][0] for j in a}) for a in first.values())
    graphs = {name: [[False]*N for _ in R] for name in ("pooled", "minimum", "branches")}
    for i in R:
        for d in R:
            ok = [ys[d] == route.DEST[i, s] for s, ys in data]
            graphs["pooled"][i][d] = 5*sum(ok) >= 4*270
            graphs["minimum"][i][d] = all(5*sum(ok[j] for j in jobs) >= 4*len(jobs)
                                           for jobs in service.values())
            graphs["branches"][i][d] = 5*sum(all(ok[j] for j in jobs) for jobs in many) >= 4*74
    result = {}
    for k, graph in graphs.items():
        v = cover.width(graph)
        cover.verify(graph, v)
        identity = value(graph, ID)
        planted = value(graph, method)
        assert max(identity, planted) <= v[0]
        result[k] = (identity, planted, v)
    assert result["minimum"][2][0] <= result["pooled"][2][0]
    return result


def sums(data):
    services = [s for s, _ in data]
    bindings = [[route.INVERSE[s, y] if y >= 0 else -1 for y in row] for s, row in data]
    return bound.assess(bindings, services)


def cut(row):
    assert row["stage"] == "complete"
    arm, channel = row["arm"], row["channel"]
    high = lambda a, b: 5*a >= 4*b
    if channel == "text":
        return high(row["direct"], row["total"])
    if channel == "take" or arm == "average":
        return 5*row["local"] <= row["total"]
    assert channel == "there" and arm in ("mapped", "rotated")
    return (row["recovered"] == 23 and row["gap"] > 0 and high(row["given"], row["total"])
            and high(row["reserved_given"], row["reserved_total"])
            and (arm == "mapped" or row["direct"]*10 <= row["total"]))
