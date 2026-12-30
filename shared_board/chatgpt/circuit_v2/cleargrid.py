"""CLEARGRID. Reconstruct a table from noisy triples under explicit promises.

No study imports. The solver sees a size and given triples, with at most one
incorrect symbol per row. For the other promise the caller transposes first.
Returns a completion certificate on success or raises on insufficient evidence.
"""
from collections import Counter


def require(ok, why):
    if not ok:
        raise ValueError(why)


def reliable(n, data):
    """Singleton outputs in rows containing a duplicate cannot be errors."""
    given = {}
    labels = set(range(n))
    for i, j, v in data:
        require(i in labels and j in labels and v in labels, "invalid observation")
        require((i, j) not in given, "given twice")
        given[i, j] = v
    current = {}
    for i in range(n):
        row = [(j, v) for (a, j), v in given.items() if a == i]
        counts = Counter(v for j, v in row)
        require(len(row) >= 3, "fewer than three examples in a row")
        require(len(row) - len(counts) <= 1, "more than one forced error")
        if len(counts) < len(row):
            current.update({(i, j): v for j, v in row if counts[v] == 1})
    return given, current


def remaining(n, grid, reverse=False):
    """One synchronous pass of the quadrangle criterion on retained rows."""
    rows = sorted({i for i, _ in grid}, reverse=reverse)
    cols = list(range(n))
    if reverse:
        cols.reverse()
    # Each pivot determines possible top and left neighbors. Two occurrences
    # of that ordered triple constrain their opposite corners to agree.
    known, holes = {}, []
    for i in rows:
        for j in cols:
            if (i, j) not in grid:
                continue
            u = grid[i, j]
            for a in rows:
                if a == i or (a, j) not in grid:
                    continue
                for b in cols:
                    if b == j or (i, b) not in grid:
                        continue
                    key = (grid[a, j], u, grid[i, b])
                    if (a, b) not in grid:
                        holes.append(((a, b), key))
                    else:
                        v = grid[a, b]
                        require(known.setdefault(key, v) == v, "inconsistent rectangles")
    extra = {}
    for site, key in holes:
        if key in known:
            v = known[key]
            require(extra.setdefault(site, v) == v, "inconsistent conclusions")
    return extra


def orbit(a, b):
    """Generate the only possible rows given two rows with a transitive shift."""
    labels = set(range(len(a)))
    require(len(a) == len(b) and set(a) == set(b) == labels, "not permutations")
    shift = dict(zip(a, b, strict=True))
    vals = []
    current = tuple(a)
    for _ in range(len(a)):
        vals.append(current)
        current = tuple(shift[x] for x in current)
    require(current == tuple(a), "does not return")
    require(len({v[0] for v in vals}) == len(a), "not a full cycle")
    return vals


def solve(n, data, reverse=False):
    """No labels from omitted cells or latent permutations are accepted."""
    require(n >= 3, "width")
    given, grid = reliable(n, data)
    rows = sorted({i for i, _ in grid}, reverse=reverse)
    require(len(rows) >= 2, "no pair of rows")
    lengths = [len(grid)]
    while len(grid) < n*len(rows):
        fresh = remaining(n, grid, reverse)
        require(fresh, "not enough rectangles")
        grid.update(fresh)
        lengths.append(len(grid))
    complete = {i: tuple(grid[i, j] for j in range(n)) for i in rows}
    models = orbit(complete[rows[0]], complete[rows[1]])
    out, changed = {}, []
    for i in range(n):
        row = [(j, v) for (a, j), v in given.items() if a == i]
        trials = Counter()
        for k, vector in enumerate(models):
            trials[k] = sum(vector[j] == v for j, v in row)
        winners = [k for k, hits in trials.items() if hits >= len(row)-1]
        require(len(winners) == 1, "no unique row within budget")
        values = models[winners[0]]
        require(i not in complete or complete[i] == values, "contradiction")
        out[i] = values
        changed.extend((i, j) for j, v in row if v != values[j])
    require(len(set(out.values())) == n, "repeated row")
    return tuple(out[i] for i in range(n)), tuple(sorted(changed)), tuple(lengths)
