"""Public-only recount of movement permissions, clause order and controls."""
from collections import defaultdict
from pathlib import Path
import sys,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
from mandate_totals import ARMS,ROUTES,judge
from test_propername_public import table


def check(study="mandate",arms=ARMS):
    assert not sys.flags.optimize
    t=defaultdict(list)
    t["trials"]=list(table(study,"trials"))
    fits={(q["seed"],q["arm"]):q for q in table(study,"fits")}
    seeds=sorted({i for i,_ in fits})
    assert seeds and len(fits)==len(arms)*len(seeds)
    assert len(t["trials"])==len(fits)*2984
    bycase={}
    for r in t["trials"]:
        assert (r["seed"],r["arm"])in fits
        assert 1<=r["clauses"]<=10
        key=(r["panel"],r["pair"],r["want"],r["hash"],r["form"],r["slot"])
        assert bycase.setdefault(r["idx"],key)==key
        for path in ROUTES:
            p=[float(r[path+"_"+k]) for k in ("hold","text","draw")]
            assert abs(sum(p)-1)<1e-6 and min(p)>=0 and max(p)<=1
            assert p[r[path]]==max(p)
    n=defaultdict(int)
    for q in table(study,"steps"):
        k=q["seed"],q["arm"]
        n[k]+=1
        assert n[k]==q["step"] and float(q["loss"])>=0 and float(q["gradient"])>=0
    for (seed,a),r in fits.items():
        assert n[seed,a]==r["steps"]==512 and r["batch"]==64
        assert (r["pairs"],r["flat_same"],r["final_same"],r["ordered_same"])==(384,384,192,0)
        for k in ("report","before","after","fit","repeat","source","course","test"):
            assert re.fullmatch("[a-f0-9]{64}",r[k])
        if a=="flat":assert len({r[k+"_hash"]for k in ROUTES})==1
    for i in seeds:judge(t,i,arms)
    for tag in ("forms","decision"):assert t[tag]==list(table(study,tag))
    print(study,len(t["trials"]),"proposals",len(t["decision"]),"routes",
         sum(r["accept"]for r in t["decision"]if r["path"]=="forward"),"passed")


if __name__=="__main__":check()
