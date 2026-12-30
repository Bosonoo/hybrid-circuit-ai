"""Exhaustive miniature classification and reverse-order checks for LABELDOOR."""
from fractions import Fraction as F
from itertools import combinations, product
from pathlib import Path
from random import Random
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import labeldoor as ld


def brute(observation, values, target):
    # Try all mappings from observable keys to the distinct response values.
    keys = sorted(set(observation))
    destinations = set(target)
    w = [F(1,len(destinations)*target.count(t)) for t in target]
    best = F(0)
    for u in product(sorted(set(values)),repeat=len(keys)):
        f = dict(zip(keys,u))
        achieved = sum(x for x,v,z in zip(w,values,observation) if f[z]==v)
        best = max(best,achieved)
    return best


def reference(L,R,T,Y,N,P):
    z = [(N[a],N[b]) for a,b in zip(L,R)]
    values = [Y[t] for t in T]
    both = list(zip(L,R))
    keyA = [(a,N[b]) for a,b in both]
    keyB = [(N[a],b) for a,b in both]
    answer = {}
    commands = list(set(z))
    for f,prefix in ((values,""),(P,"match_")):
        answer[prefix+"answers"] = brute(z,f,T)
        answer[prefix+"left"] = brute(keyA,f,T)
        answer[prefix+"right"] = brute(keyB,f,T)
        answer[prefix+"ids"] = brute(both,f,T)
        best = F(0)
        for mask in product([0,1],repeat=len(commands)):
            ch = dict(zip(commands,mask))
            key = [(pair,r if ch[pair] else l) for pair,l,r in zip(z,L,R)]
            best = max(best,brute(key,f,T))
        answer[prefix+"choose"] = best
    def twins(visit):
        pairs = [(i,j) for i,j in combinations(range(len(T)),2)
                 if visit[i]==visit[j] and values[i]!=values[j]]
        return len(pairs),sum(P[i]==values[i] and P[j]==values[j] for i,j in pairs)
    return answer,twins(keyA),twins(keyB)


class TestLookup(unittest.TestCase):
    def check(self,L,R,T,Y,N,P):
        expected,A,B = reference(L,R,T,Y,N,P)
        observed = ld.score(L,R,T,Y,N,P)
        self.assertEqual(observed,ld.score(L[::-1],R[::-1],T[::-1],Y,N,P[::-1]))
        nums,values = observed
        for field in expected:
            self.assertEqual(expected[field],values[field])
        self.assertEqual(A,(nums["a_twins"],nums["a_hits"]))
        self.assertEqual(B,(nums["b_twins"],nums["b_hits"]))
        return values

    def test_weighting(self):
        vals = self.check([0,0,1],[2,3,3],[0,0,1],[0,1],[0,0,1,1],[0,0,1])
        self.assertEqual(vals["answers"],F(1,2))
        self.assertEqual(vals["left"],1)
        self.assertEqual(vals["right"],F(3,4))

    def test_choose_identity(self):
        vals = self.check([0,1,0,0],[2,2,3,4],[0,1,0,1],[1,0],
                          [0,0,1,23,23],[1,0,1,0])
        self.assertEqual(vals["answers"],F(1,2))
        self.assertEqual(vals["stronger"],F(3,4))
        self.assertEqual(vals["choose"],1)

    def test_random_tables(self):
        rng = Random(602783)
        for j in range(48):
            L,R = map(list,zip(*rng.sample(list(product(range(2),range(2,5))),4)))
            T = [rng.randrange(3) for _ in L]
            N = [rng.choice([0,1,23]) for _ in range(5)]
            P = [rng.choice([0,1,23]) for _ in L]
            self.check(L,R,T,[1,0,1],N,P)

    def test_tie_as_distinct_symbol(self):
        v = self.check([0,0],[2,3],[0,1],[0,1],[1,0,23,23],[23,23])
        self.assertEqual(v["answers"],F(1,2))
        self.assertEqual(v["correct"],0)
        self.assertEqual(v["match_answers"],1)

    def test_duplicate_and_empty(self):
        with self.assertRaises(AssertionError):
            ld.score([0,0],[1,1],[0,1],[0,1],[1,0],[0,1])
        with self.assertRaises(ValueError):
            ld.weights([])


if __name__ == "__main__":
    unittest.main()
