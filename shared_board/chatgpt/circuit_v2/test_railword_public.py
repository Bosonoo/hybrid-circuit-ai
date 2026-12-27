"""Replay aggregate table diagnostics from purely synthetic station indices."""
from pathlib import Path
import sys,csv
sys.path.insert(0,str(Path(__file__).resolve().parent))
import railword_cases as x


def rows(name):
    for file in sorted((Path(__file__).parent/"metrics").glob("railword_"+name+"_???.csv")):
        with file.open(encoding="utf-8",newline="")as f:
            yield from csv.DictReader(f)


def check():
    perfect=x.diagnose(x.REAL)
    assert perfect["all_n"]==perfect["all_strict"]==12167
    assert perfect["held_n"]==perfect["held_strict"]==596
    assert perfect["distinct_n"]==589 and perfect["correct_rotation"]==23
    assert x.diagnose(dict.fromkeys(x.REAL,-1))["held_last"]==0
    assert x.diagnose(dict.fromkeys(x.REAL,0))["collisions"]==23*253
    assert sorted(x.swap())==list(range(23)) and not any(j==v for j,v in enumerate(x.swap()))
    index=lambda r:(r["seed"],r["arm"],r["variant"])
    panels={(*index(r),int(r["panel"])):r for r in rows("panels")}
    table={index(r):r for r in rows("mapping")}
    cells={index(r):r for r in rows("cells")}
    fits=list(rows("writers"))
    assert 3*len(cells)==len(panels)==3*len(table)==18*len(fits)
    assert len({(r["seed"],r["arm"])for r in fits})==len(fits)
    for ref in fits:
        base=None
        tests=[]
        for m in x.MODES:
            key=(ref["seed"],ref["arm"],m)
            facts=table[key]
            answers=cells[key]
            full={}
            for j,deck in enumerate(x.DECK):
                obs=panels[(*key,j)]
                vals=list(map(int,answers["p"+str(j)].split()))
                assert len(vals)==int(obs["n"])==len(deck)
                assert all(-1<=v<23 for v in vals)
                full.update({(s,k):a for a,(s,k,y)in zip(vals,deck,strict=True)})
                agree=[int(v==y)for v,(_,_,y) in zip(vals,deck,strict=True)]
                alt=sum(a==x.REAL[x.swap()[s]if m=="substitute"else s,k]for a,(s,k,_)in zip(vals,deck,strict=True))
                assert sum(agree)==int(obs["complete"])<=int(obs["chosen"])
                assert alt==int(obs["effective"])<=int(obs["valid"])<=int(obs["end"])<=len(deck)
                assert int(obs["valid"])==sum(v>=0 for v in vals)
                gaps=[(x.POS[v]-x.POS[y])%23 for v,(_,_,y)in zip(vals,deck,strict=True)if v>=0]
                assert int(obs["distance"])==sum(min(d,23-d)for d in gaps)
                assert int(obs["neighbour"])==sum(d in (1,22)for d in gaps)
            assert j==2
            if base is None:base=agree
            stats=x.diagnose(full)
            assert all(int(facts[k])==v for k,v in stats.items())
            assert int(facts["repaired"])==sum(a>b for a,b in zip(agree,base))
            assert int(facts["spoiled"])==sum(a<b for a,b in zip(agree,base))
            passed=sum(agree)>=103 and int(obs["end"])==114 and stats["held_strict"]>=537
            assert bool(int(facts["gate"]))==passed
            tests.append(passed)
        assert bool(int(ref["passed"]))==all(tests[:4])
    print("RAILWORD replayed",len(fits),"fits",len(cells),"maps",len(panels),"panels")


if __name__=="__main__":check()
