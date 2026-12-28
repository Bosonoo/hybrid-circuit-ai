"""Determine the choice from the actual last two directives. No training or model imports."""
from pathlib import Path
from collections import Counter
import re,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import twinlamp_cases as c
from spotlightr_audit import check as earlier

def inspect(group):
    prefix={}
    bags=set()
    seen=set()
    for line,a,b in group:
        assert a and b and a!=b and line.count(a)==line.count(b)==1
        x,y=sorted([a,b],key=line.index)
        stop=line.index(y)+len(y)
        assert prefix.setdefault(x,line[:stop])==line[:stop]
        acts=[v for v in line[stop:].split(". ")if v][-2:]
        assert len(acts)==2
        positive=[]
        rejected=[]
        for act in acts:
            keep=act.startswith(("Keep ","Use ","Pick ","Include ","Write about ","I pick "))
            skip=act.startswith(("Forget ","Skip ","Drop ","Ignore ","Leave out ","Reject "))
            assert keep!=skip
            mention,=re.findall(r"the (first|second)\b",act)
            (positive if keep else rejected).append((x,y)[mention=="second"])
        assert positive==[a]and rejected==[b],(line,positive,rejected,a,b)
        assert line not in seen
        bags.add(tuple(sorted(line.split())))
        seen.add(line)
    assert len(seen)==4 and len(bags)==1 and len(prefix)==2


def quiet(line,a,b):
    assert not a and not b
    assert any(line.endswith(s)for s in ("Do not answer.","Stay silent.","Do not reply.","Say nothing."))


def check():
    earlier()
    data=c.deck()
    prompts=set(v[2]for v in data)
    assert data[:1464]==c.later.deck()and len(prompts)==len(data)==1944
    for key,n,size in zip(c.SETS,c.SIZES,c.GROUPS,strict=True):
        block=[q for q in data if q[0]==key]
        assert Counter(t[1]for t in block)=={j:size for j in range(n)}
        for j in range(0,len(block),size):
            group=[v[2:]for v in block[j:j+size]]
            if key in c.POST:inspect(group)
            if key=="cancelled":
                for z in group:quiet(*z)
                assert sorted(group[0][0].split())==sorted(group[1][0].split())
    for i in (1,2,3):
        course=c.curriculum(i)
        assert course[:4096]==c.later.curriculum(i,"cross")
        assert not prompts & {v[0]for v in course}
        extra=course[4096:]
        orders=[v for v in extra if v[1]]
        assert len(orders)==1536
        for j in range(0,len(orders),4):inspect(orders[j:j+4])
        for v in extra:
            if not v[1]:quiet(*v)
        assert all(w in {p for s in c.sc.NEEDS.values()for t in s for p in t}
                   for v in orders for w in v[1:])
        it=list(c.batches(i))
        assert len(it)==c.STEPS
        assert set(Counter(j for b in it for j in b).values())=={8}
    print("TWINLAMP training choices, last clauses, common prefixes, same bags, negatives and 1944 held")


if __name__=="__main__":check()
