"""A second check of the matching extrema using target events and augmenting paths.

Only the standard library. There is no enumeration of perfect matchings or use of
the bit-sliced counting code here. The inputs are the same saved decisions.
"""
from itertools import product
from pathlib import Path
import argparse
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import factortable_layout as layout
import rulepatch_cases as task


class Audit:
    def __init__(self, n, edges, reverse=False):
        self.n, self.edges, self.reverse = n, edges, reverse
        assert n > 0 and len(edges) == len(set(edges))
        assert all(0 <= i < n and 0 <= j < n for i, j in edges)
        self.k = len(edges)
        self.rows = [[] for _ in range(n)]
        self.cols = [[] for _ in range(n)]
        self.blocks = []
        self.by_cell = {}
        for e, (i,j) in enumerate(edges):
            self.rows[i].append(e)
            self.cols[j].append(e)
            self.by_cell[i,j] = e
        for e, (i,j) in enumerate(edges):
            self.blocks.append(frozenset(self.rows[i]+self.cols[j])-{e})
        self.row_order = sorted(range(n), key=lambda i:(len(self.rows[i]),i), reverse=reverse)
        self.choices = [x[::-1] if reverse else x for x in self.rows]
        assert self.complete(frozenset()) is not None
        self.cache = {}

    def complete(self, forced):
        # Require the prescribed edges. Use an augmenting path algorithm
        # on the rows and columns still available.
        partial = {self.edges[e][1]:self.edges[e][0] for e in forced}
        used = set(partial.values())
        if len(used) != len(forced):
            return None
        locked = set(partial)
        alloc = {}
        def add(i, seen):
            for e in self.choices[i]:
                j = self.edges[e][1]
                if j in locked or j in seen:
                    continue
                seen.add(j)
                if j not in alloc or add(alloc[j], seen):
                    alloc[j] = i
                    return True
            return False
        for i in self.row_order:
            if i not in used and not add(i,set()):
                return None
        partial.update(alloc)
        selected = frozenset(self.by_cell[i,j] for j,i in partial.items())
        assert len(selected) == self.n == len(set(partial.values())) and forced <= selected
        return selected

    def support(self, cell):
        i,j = cell
        assert (i,j) not in self.by_cell
        for e,f in product(self.rows[i],self.cols[j]):
            a = frozenset((e,f))
            assert len(a) == 2 and f not in self.blocks[e]
            if a not in self.cache:
                self.cache[a] = self.complete(a) is not None
            yield e*self.k+f, a, self.cache[a]

    def optimum(self, events):
        # Each family is a target. A member is a set of two forced edges.
        # Within a target distinct members cannot both occur. Branch on a
        # target served by fewest surviving pairs, then on skipping it.
        best, witness, calls = 0, self.complete(frozenset()), 0
        groups = tuple(tuple(sorted(g,key=sorted,reverse=self.reverse)) for g in events if g)
        def visit(pending, forced, hits):
            nonlocal best, witness, calls
            calls += 1
            if calls > 200000:
                raise ArithmeticError('audit search limit')
            if hits+len(pending) <= best:
                return
            if not pending:
                W = self.complete(forced)
                if W is not None:
                    best, witness = hits, W
                return
            i = min(range(len(pending)),key=lambda r:(len(pending[r]),r))
            rest = pending[:i]+pending[i+1:]
            for a in pending[i]:
                extra = a-forced
                banned = frozenset().union(*(self.blocks[e] for e in extra))
                options = [tuple(g for g in group if g.isdisjoint(banned)) for group in rest]
                options = tuple(x for x in options if x)
                if hits+1+len(options)<=best:
                    continue
                # Test extension of the partial matching. Failure cannot
                # be repaired by adding further constraints.
                if self.complete(forced|a) is not None:
                    visit(options, forced|a, hits+1)
            visit(rest,forced,hits)
        visit(groups,frozenset(),0)
        assert sum(any(pair<=witness for pair in group) for group in groups) == best
        return best, witness, calls


def analyse(reverse=False, strict=False):
    # In strict mode only the exception extremum changes. The auxiliary
    # supports remain unconditional to check the published ordinary cuts.
    mode = "strict" if strict else "paired"
    def load(t):
        return list(layout.load("rulepatch_"+t))
    def key(r):
        return (int(r["table"]),int(r["seed"]),int(r["step"]))
    def job(r):
        return key(r)+(int(r['decay']),r['split'])
    ordered = lambda l: sorted(l,reverse=reverse)
    def run(r):
        return key(r)+(r["arm"],r["split"])
    rows = {run(r):r for r in load('runs')}
    scores = {job(r):r for r in load('scores') if r['mode']==mode}
    known = {(job(r),r['panel']):r for r in load('cuts')}
    stripes = {}
    for r in load('letters'):
        items = stripes.setdefault(run(r),[])
        assert int(r['stripe'])==len(items)
        items.append(r['choices'])
    claimed, checks = {}, {}
    for t in ordered(task.TABLES):
        cells = task.full(t)
        audit = Audit(task.COUNT,[v[:2] for v in cells[300:415]],reverse)
        idx, lft, rgt, _ = task.assignment(t)
        goals = {i:(a,b) for i,a,b in zip(idx,lft,rgt,strict=True)}
        goals.update({i:(cells[i][2],)*2 for i in range(415,529)})
        supports = {i:list(audit.support(cells[i][:2])) for i in ordered(goals)}
        assert all(any(valid for pos,a,valid in s) for s in supports.values())
        for k in ordered(x for x in scores if x[0]==t):
            _, seed, step, decay, split = k
            main = decay and split=="physical"
            values = []
            for arm in ("left","right"):
                g=k[:3]+(arm if decay else arm+"0", split)
                assert rows[g]["digest"]==task.signature(stripes[g])
                # Decode by direct symbol indexing, checking the diagonal.
                text="".join(stripes[g]).replace(".","")
                assert len(text)==115**2 and text[::116]==rows[g]["monitor"].replace(".","")
                values.append([ord(v)-ord("a") for v in text])
            assert all(0<=v<=23 for col in values for v in col)
            hits, events, ideal, separate = {}, [], 0, 0
            for i in ordered(goals):
                both = []
                options = []
                either = [False,False]
                for pos,a,valid in supports[i]:
                    ok = [values[j][pos]==goals[i][j] for j in (0,1)]
                    if valid:
                        valid_hit = all(ok)
                        if strict:
                            valid_hit = valid_hit and not any(
                                values[m][e*116] == goals[i][m] for e in a for m in (0,1))
                        if i < 300 and valid_hit != bool(main):
                            options.append(a)
                        both.append(all(ok))
                    either = [x or y for x,y in zip(either,ok,strict=True)]
                hits[i] = all(both),any(both)
                if i < 300:
                    events.append(options)
                else:
                    ideal += any(all(values[j][pos]==goals[i][j] for j in (0,1))
                                 for pos,a,valid in supports[i])
                    separate += all(either)
            for panel,g in (("exceptions",idx),("reserved",range(415,529))):
                z=known[k,panel]
                assert sum(hits[i][0]for i in g)==int(z["always"])
                assert sum(not hits[i][1]for i in g)==int(z["never"])
            value, matching, calls = audit.optimum(events)
            x = 23-value if main else value
            assert x == int(scores[k]["x_min" if main else "x_max"])
            used = {i:j for j,(i,q) in enumerate(audit.edges) if j in matching}
            other = {q:j for j,(i,q) in enumerate(audit.edges) if j in matching}
            count = 0
            for i in idx:
                row,col = cells[i][:2]
                j=used[row]*115+other[col]
                if strict and any(values[m][116*e] == goals[i][m]
                                  for e in divmod(j,115) for m in (0,1)):
                    continue
                count += all(values[m][j]==goals[i][m] for m in (0,1))
            assert x==count
            claimed[k]=(x,sum(hits[i][0]for i in idx),
                        sum(hits[i][1]for i in range(415,529)),ideal,separate)
            checks[k]=calls
    assert len(claimed)==len(checks)==72
    return claimed,checks

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reverse", action="store_true")
    args=parser.parse_args()
    assert sys.flags.isolated and __debug__
    for strict in (False,True):
        full, work = analyse(args.reverse,strict)
        print("Verified",len(full),"extrema for","strict" if strict else "paired")
        print("Using published decisions. Visited",sum(work.values()),"partial choices")
        print("Digest",task.signature(sorted(full.items())))


if __name__=="__main__":
    main()
