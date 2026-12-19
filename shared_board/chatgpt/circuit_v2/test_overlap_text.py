"""Agreement with a direct substring search, including speaker boundaries."""
from random import Random
import unittest
from overlap_text import build,matches,symbols,normalized,SIZE


class Reuse(unittest.TestCase):
    def test_bounds(self):
        words=normalized(b"We stopped under an old shoe, and ate many grapes by the water.")
        self.assertEqual(len(words),13)
        self.assertEqual(matches(words,build(b" ".join(words))),[[0,13]])
        self.assertEqual(matches(words,build(b" ".join(words[:7]+[b"\x00"]+words[7:]))),[])
        self.assertEqual(matches(words[:10],build(b" ".join(words))),[])
        self.assertEqual(matches(words,build(b" ".join(words[:-1]))),[[0,12]])
        self.assertEqual(matches(words,build(b" ".join(words[1:]))),[[1,13]])

    def test_filter_is_not_proof(self):
        w=normalized(b"This is one long sample sentence for searching through many printed stories")
        wrong=build(b" ".join([b"other"]*12))
        self.assertEqual(matches(w,(wrong[0],symbols(w),wrong[2])),[])

    def test_direct(self):
        r=Random(719)
        for _ in range(120):
            line=[r.choice([b"one",b"two",b"three"]) for _ in range(r.randint(20,60))]
            ref=list(line)
            answer=list(line)
            for _ in range(4):
                ref[r.randrange(len(line))]=b"\x00"
                answer[r.randrange(len(line))]=r.choice(line)
            spans=matches(answer,build(b" ".join(ref)))
            longest=max((b-a for a,b in spans),default=0)
            covered={j for a,b in spans for j in range(a,b)}
            expect=0
            check=set()
            for i in range(len(answer)):
                for j in range(len(ref)):
                    size=0
                    while j+size<len(ref) and i+size<len(answer) and answer[i+size]==ref[j+size]:
                        size+=1
                    if size>=SIZE:
                        check.update(range(i,i+size))
                        expect=max(expect,size)
            self.assertEqual((longest,covered),(expect,check))
