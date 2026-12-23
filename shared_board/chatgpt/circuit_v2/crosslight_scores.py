"""CROSSLIGHT. Reconstruct free-answer behaviour using only public correctness bits."""
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import incharacter_cases as c
from rivermark_scores import source

SHAPES=dict(fixed=("0000","1111"),device=("0101","1010"),
            ownership=("0011","1100"),joint=("0110","1001"))
QUERIES=("job","tool","effect")


def classify(pattern):
    assert len(pattern)==4 and set(pattern)<=set("01x")
    if "x" in pattern:return "missing"
    return next((k for k,p in SHAPES.items()if pattern in p),"mixed")


def derive():
    bins=defaultdict(dict)
    for z in source("items"):
        d=int(z["change"])
        j=int(z["j"])
        seed=int(z["seed"])
        form=z["form"]
        arm=z["arm"]
        assert 1<=seed<=3 and form in c.FORMS and arm in c.ARMS and j in range(24) and d in range(4)
        a,b=int(z["swapped"]),int(z["usable"])
        assert (a,b)==c.DIRECTIONS[d]
        jobs,tools=c.held()[j]
        assert jobs[a^b]==int(z["job_id"]) and tools[b]==int(z["device_id"])
        cell=bins[seed,arm,form,j]
        assert d not in cell
        cell[d]=z
    rows=[]
    tally=defaultdict(Counter)
    for (seed,arm,form,j),cell in sorted(bins.items()):
        assert set(cell)==set(range(4))
        for q in QUERIES:
            bits=""
            correct=""
            expect=""
            for d,(a,b)in enumerate(c.DIRECTIONS):
                row=cell[d]
                yes,no=[int(row[k+"_"+q])for k in ("answer","alternative")]
                assert (yes,no)in ((1,0),(0,1),(0,0))
                target=a^b if q=="job" else b
                correct+=str(yes)
                expect+=str(target)
                bits+=str(target^no) if yes or no else "x"
            kind=classify(bits)
            assert expect==("0110" if q=="job" else "0101")
            hit=int(bits==expect)
            assert hit==int(correct=="1111")
            rows.append(dict(seed=seed,arm=arm,form=form,j=j,query=q,kind=kind,
                          pattern="p"+bits,exact=hit,individual=correct.count("1"),
                          evidence=sha256(json.dumps([cell[d]["receipt"] for d in range(4)]).encode()).hexdigest()))
            v=tally[seed,arm,form,q]
            v[kind]+=1
            v["exact"]+=hit
            v["individual"]+=correct.count("1")
    sums=[]
    for (seed,arm,form,q),counter in sorted(tally.items()):
        assert sum(counter[n]for n in (*SHAPES,"mixed","missing"))==24
        sums.append(dict(seed=seed,arm=arm,form=form,query=q,**{n:counter[n]for n in
                    (*SHAPES,"mixed","missing","exact","individual")}))
    return rows,sums


def emit():
    import report
    rows,sums=derive()
    if not rows:return
    for j in range(0,len(rows),600):
        report.output("crosslight_items_%02d.csv"%(j//600+1),rows[j:j+600])
    report.output("crosslight_totals.csv",sums)
    print("CROSSLIGHT",len(rows),len(sums))


if __name__=="__main__":emit()
