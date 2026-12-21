"""Proof checks for the paired public story recount."""
from unittest import TestCase
from narrator import grade,pick,combine,panel,FOLLOW


def sample(words=1200,cover=180,span=31,**overrides):
    both=dict(nwords=words,through=1,index=0,seed=2,view="plain",arm="sample",mode="long")
    a=dict(**both,side=0,pair=0,stopped_reply=1,variety=.9,name_first=900,item_first=899,
           name_last=901,item_last=902,early=1,late=1,alternative=0,job=1,use=1,switch=1,
           ok=1,all_answers=1,needed=1,proof="id",**{"get_"+k:1 for k in FOLLOW})
    a.update(overrides)
    b=dict(**both,all8=cover,all_longest=span,strict=int(cover<=words*.15 and span<32))
    return grade(a,b)


class Stories(TestCase):
    def test_source_boundaries(self):
        self.assertEqual(sample()["strict"],1)
        self.assertEqual(sample(cover=181)["trade"],0)
        self.assertEqual(sample(span=32)["strict"],0)
        self.assertEqual(sample(span=32)["through"],1)

    def test_rank(self):
        def value(j,**rest):
            record=dict(sample(),controls=1,j=j,seed=1,view="rival",arm="large")
            record.update(rest)
            return record
        self.assertIsNone(pick([value(0,source=0)]))
        c=value(7,overlap=9)
        self.assertEqual(pick([c,value(0,answers=7),value(1,parts=3),value(2),
                               value(3,overlap=7,controls=0)]),c)
        self.assertEqual(pick([value(3),value(2)])["j"],2)

    def test_strict_pairs(self):
        g=sample()
        rows=[dict(j=j,seed=2,view='plain',arm='sample',**combine([g,g],dict(wait=1,clarify=1,correct=1,topic=int(j!=3)))) for j in range(12)]
        totals=panel(rows,False)
        self.assertEqual([totals[k] for k in ("both_pairs","full","full_pairs")],[6,11,5])
        self.assertEqual(combine([g,g],{})["controls"],-1)

    def test_inconsistent(self):
        with self.assertRaises(AssertionError):
            sample(item_last=900)
