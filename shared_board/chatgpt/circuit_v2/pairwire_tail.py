"""PAIRWIRE. Stress the endgame and the constant in the adaptive bound.

Every number entering a strict test is rational. The two-sink examples
satisfy the required first-use comparisons. No feasibility of the whole
adaptive second column is assumed. The collapsed pair is a negative control.
"""
import argparse
from fractions import Fraction as Q
from itertools import combinations, product
from pathlib import Path
import sys
from time import monotonic

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pairwire import table
from pairwire_length import setup, predecessor
from pairwire_frontier import certified


def special(n, r, mode, perturb, power=288):
    """Sixteen candidate sites, with both sinks and a common background."""
    j, g = setup(n, r)
    c, a = r-1, n+2*(r-1)
    target = j+r*c/(n*n*2**power)
    image = lambda u: predecessor(n, r, target, u)
    v = image(r)
    assert v == (g-target)*a/(1-target) and 0 < v < c
    noise = Q(1, 2**(power+8))
    q = 16
    u = [Q(0)]*q
    if mode == 0:
        background = noise
    else:
        background = Q(0)
        u[mode] = noise
    total = background + sum(u)
    assert total == noise
    # Site 0 is at a deficit JUST ABOVE the first iterate. Moving an
    # E numerator off zero can allow this despite an A-to-A gap > L.
    s = [v+total*v/(4*n)]
    m = 1 << (power+48)
    for _ in range(1, q-1):
        nxt = image(s[-1])*Q(7, 8)
        s.append(Q(m*nxt.numerator//nxt.denominator, m))
    assert s[-1] > 0 and all(x > y for x, y in zip(s, s[1:]))
    if perturb:
        s[2] = s[1]
    s.append(r)
    weights = [r-t for t in s[:-1]]+[r]
    token = [Q(0)]*(q-1)+[r]
    numer = [r-t for t in s]
    assert all(1 <= t <= r for t in weights)
    assert all(0 <= num <= t for t, num in zip(weights, numer))
    m0 = total/n
    alpha = [numer[i]-weights[i]*m0-token[i]+r*m0 for i in range(q)]

    def A(i, p):
        return (total-u[i]-u[p]+numer[i]+token[p])/(n-2+weights[i]+r)

    def B(i, p, z):
        return (total-u[i]-u[p]-u[z]+numer[i]+numer[p]+r)/(
            n-3+weights[i]+weights[p]+r)

    arrows = set()
    tested = witnesses = hidden = ordered = 0
    for i, p in combinations(range(q), 2):
        x, y = A(i, p), A(p, i)
        highs = [B(i, p, z) for z in range(q) if z not in (i, p)]
        assert max(highs)-min(highs) <= g < 2*j
        for rec, partner, low in ((i, p, x), (p, i, y)):
            for high in highs:
                tested += 1
                if abs(high-low) > target:
                    assert high > low
                    witnesses += 1
                    arrows.add((partner, rec))
                    remainder = total-u[i]-u[p]
                    assert s[partner] < image(s[rec])-Q(38, 100)*c*remainder/n
        if not ({(p, i), (i, p)} & arrows):
            if abs(x-y) > target:
                ordered += 1
                assert abs(alpha[i]-alpha[p]) > Q(187, 100)*r
                assert (x-y)*(alpha[i]-alpha[p]) > 0
            else:
                hidden += 1
                assert (i, p) == (1, 2) and perturb
                # Count the admissible common first readings on the
                # densest half, including both alternative holders.
                middle = (max(highs)+min(highs))/2
                subsets = [[z for z in highs if z <= middle],
                           [z for z in highs if z > middle]]
                retained = max(subsets, key=len)
                assert len(retained) >= 5
                values = retained+[x, y]
                assert max(values)-min(values) <= target
    sinks = [i for i in range(q) if all(a != i for a, _ in arrows)]
    assert sinks == [0, q-1] and hidden == int(perturb)
    # Every source also points to the low-message sink. In particular
    # 2R/B - J = R/A - R/B is positive. Do not drop those arrows.
    expected = {(i, p) for i in range(1, q-1) for p in (*range(i), q-1)}
    if perturb:
        expected.remove((2, 1))
    assert arrows == expected
    assert A(0, q-1)-A(q-1, 0) > target and s[0] > image(r)
    assert s[0] < image(r)+Q(105, 100)*total*c/n
    upper = certified(n, r, target, power+80)
    assert upper and len(upper) >= q
    # Verify the stricter conclusions in the unperturbed chain.
    if not perturb:
        assert all(upper[-2-i] > s[i] for i in range(1, q-1))
        assert all((i+1, i) in arrows for i in range(q-2))
    return dict(n=n, r=str(r), placement=mode, collapsed=int(perturb),
                tested=tested, witnesses=witnesses, edges=len(arrows),
                sinks=len(sinks), ordered=ordered, hidden=hidden, b=len(upper))


def bulk(n, r, power=120):
    """Exercise the nearly twofold bins and disprove equality at two."""
    j, g = setup(n, r)
    c = r-1
    a, b = n+2*c, n+3*c
    tau = r/n
    rho = 2-40*tau
    assert 1 < rho < 2 and 1+3*tau >= 1/(1-2*c/n)
    assert (1+3*tau)*(1+2*tau) <= 1+6*tau
    assert (1+6*tau)*rho-2*(1-10*tau) < 0
    assert 3*r/(b+5*c/2)-r/(a+4*c) < j-2*r*c/n**2
    scale = r/(n**3)
    target = j+r*c/(n*n*2**power)
    assert 0 < 2*scale < r/100
    eta = r*c/(100*n*2**power)
    assert 0 < eta < scale
    # First a reference with no common activity. Use full M weights,
    # deficit s and extreme holder responses. A small holder and a
    # different marked empty can be arranged independently of the B pair.
    def span(ratio):
        return (3*r-2*scale)/b-(r-ratio*scale)/a
    assert span(rho) < j < target < span(Q(2)) < g
    # Then vary M weights, denominator loss, background and endpoints.
    cases = ties = 0
    for m in (Q(0), scale/(4*n*n), scale/(2*n*n)):
        # All E messages are m with weight one. b_i=R m.
        for x, y, z in product((scale, (1+rho)*scale/2, rho*scale), repeat=3):
            for rates in product((0, 1), repeat=3):
                def mark(s, rate):
                    d = (s-r*m)/(1-m)
                    weight = r-rate*d
                    # With all E messages equal to m, s=R-num+weight*m.
                    num = r-s+weight*m
                    assert 1 <= weight <= r and 0 <= num <= weight
                    assert s == r*(1-m)-num+weight*m+r*m
                    assert s > n*n*m and s > eta and r*m <= 2*s/n
                    return weight, num
                u = [mark(s, t) for s, t in zip((x,y,z), rates)]
                d1 = n-2+r+u[0][0]
                d2 = n-3+r+u[1][0]+u[2][0]
                first = ((n-2)*m+u[0][1])/d1
                second = ((n-3)*m+u[1][1]+u[2][1]+r)/d2
                assert abs(first-second) <= j
                cases += 1
                ties += int(first-second == j or second-first == j)
    return dict(n=n, r=str(r), cases=cases, ties=ties, beyond_at_two=int(span(Q(2)) > target))


def main(write, reverse):
    points = [(128, Q(9, 8)), (200, Q(2)), (256, Q(2)), (400, Q(4)),
              (512, Q(4)), (10**4, Q(2))]
    checks = [(n, r, k, lost) for (n, r), k, lost in
              product(points, (0, 1, 4, 8, 14), (False, True))]
    for fn, rows, tag in [(special, checks, "sinks"), (bulk, points, "ratios")]:
        out = [fn(*a) for a in (reversed(rows) if reverse else rows)]
        if reverse:
            out.reverse()
        table("tail_"+tag, out, write)
        keys = list(out[0])[4:-1] if tag == "sinks" else list(out[0])[2:]
        print({k: sum(x[k] for x in out) for k in keys})


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    p.add_argument("--reverse", action="store_true")
    args = p.parse_args()
    start = monotonic()
    main(args.write, args.reverse)
    print(round(monotonic()-start, 4))
