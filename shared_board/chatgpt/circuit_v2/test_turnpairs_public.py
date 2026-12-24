"""Reproduce the task sequence counts directly from the public practice generator."""
from pathlib import Path
from collections import Counter
import sys,random,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table
import foreshadow_cases as cases


def expected(i):
    r=random.Random(17106749)
    select=[64*j+8*k+idx for j in range(16)for k,idx in enumerate(r.sample(range(8),8))]
    return select


def events(i):
    return [[tuple(v[2][-1]for v in seq) for seq in batch]for batch in cases.generate(i)]


def grade(t,i,allsets):
    assert len(allsets)==1024 and all(len(r)==16 for r in allsets)
    for name,selected in (("full",range(1024)),("small",expected(i))):
        u=[v for j in selected for v in allsets[j]]
        counts=Counter(u)
        rows=[".".join(map(str,v))for v in u]
        for v,n in sorted(counts.items()):
            t["sequences"].append(dict(seed=i,portion=name,turns="k"+"_".join(map(str,v)),count=n))
        book=[v for v in u if 2 in v]
        job=[v for v in u if 3 in v]
        through=sum(2 in v[v.index(3)+1:]for v in job)
        before=sum(3 in v[v.index(2)+1:]for v in book)
        t["totals"].append(dict(seed=i,portion=name,histories=len(u),posts=sum(map(len,u)),
             stories=len(book),jobs=len(job),after=sum(v[-1]!=3 for v in job),
             job_to_story=through,story_to_job=before,earlier=sum(v[0]==2 for v in book),
             late=sum(v[-1]==2 for v in book),ordered=hashlib.sha256("|".join(rows).encode()).hexdigest()))


def check():
    assert not sys.flags.optimize
    t=dict(sequences=[],totals=[])
    runs=list(table("turnpairs","runs"))
    assert [v["seed"]for v in runs]==[1,2,3]
    for v in runs:
        assert v["matched"]==16384 and v["picks"]==128
        grade(t,v["seed"],events(v["seed"]))
    for k,rows in t.items():assert rows==list(table("turnpairs",k))
    assert all(z["job_to_story"]==z["story_to_job"]==z["after"]==0 for z in t["totals"])
    print("TURNPAIRS",[(v["jobs"],v["stories"],v["job_to_story"])for v in t["totals"]])


if __name__=="__main__":check()
