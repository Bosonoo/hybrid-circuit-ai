"""Re-grade SWITCHPOINT from both frozen readings and CARRIAGE identifiers."""
from pathlib import Path
from collections import defaultdict
import csv,math,json,sys,statistics,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
import switchpoint as z

GROUPS=tuple(z.GROUPS)
HISTORY=("seed","arm","format","phase","group","j","service","flip")
REL=("direct","rival","words","reply","right","other","gap","tv")
LABELS=("true","opposite")
ROOT=Path(__file__).resolve().parent/"metrics"


def load(path):
    return json.loads(path.read_bytes())


def mark(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,allow_nan=False).encode()).hexdigest()


def rows(stem):
    for p in sorted(ROOT.glob(stem+"_???.csv")):
        with p.open("r",encoding="utf-8-sig",newline="")as f:
            yield from csv.DictReader(f)


def expect(teacher):
    out={}
    for r in teacher:
        if r["part"]!="2" or r["lead"]=="self":continue
        k=(int(r["seed"]),r["arm"],r["format"],int(r["j"]),int(r["service"]),int(r["flip"]),r["lead"])
        assert k not in out
        out[k]=(int(r["direct"]),int(r["alternative"]),r["name_hash"])
    return out


def singles(i,a,out):
    loc=z.cr.location(out,i,a)
    meta=load(loc/"exam.json")["proof"]
    assert meta==load(loc/"repeat.json")["proof"]
    d=out/f"v2switchpointcheck{i}"/a
    doc=load(d/"exam.json")
    extra=load(d/"repeat.json")
    x=doc["proof"]
    assert x==extra["proof"]and x["ref"]==meta["ref"]
    assert x["parent"]==mark(meta) and x["clock"]==meta["layout"]
    assert x["code"]["switchpoint"]==hashlib.sha256(Path(z.__file__).read_bytes()).hexdigest()
    assert {k:t for k,t in x["code"].items()if k!="switchpoint"}==meta["programs"]
    assert len(x["layout"])==16 and sum(map(sum,x["layout"]))==28197
    detail=[]
    for panel in z.FORMS:
        for idx,g in x["observed"][panel].items():
            assert len(idx)==3 and idx in ("200","201","210","211")
            for phase in z.PHASES:
                for group in z.GROUPS:
                    e=g["comparison"][phase+"_"+group]
                    assert all(len(e[v])==12 for v in (*LABELS,"change"))
                    for j,(dx,rel)in enumerate(e["change"]):
                        q=dict(seed=i,arm=a,format=panel,phase=phase,group=group,j=j,
                               service=int(idx[1]),flip=int(idx[2]),absolute=dx,relative=rel)
                        for label in LABELS:
                            for k in REL:q[label+"_"+k]=e[label][j][k]
                        detail.append(q)
    receipt=dict(seed=i,arm=a,parent=x["ref"]["whole"],original=x["parent"],proof=mark(x),
       steps=x["ticks"],seconds=doc["seconds"],recheck=extra["seconds"],code=mark(x["code"]),
       layout=mark(x["layout"]),items=mark(detail))
    return detail,receipt


def typed(q):
    def one(k,v):
        if k.endswith("_reply") or k in ("arm","format","group","phase"):return v
        if k in ("seed","j","service","flip")or k.endswith(("_direct","_words","_rival")):return int(v)
        return float(v)
    return {k:one(k,v)for k,v in q.items()}


def checks(items,targets):
    data=defaultdict(dict)
    for r in items:
        s,a,f,b,g,j,m,v=[r[k]for k in HISTORY]
        assert s in (1,2,3)and a in ("before","after") and f in z.FORMS
        assert b in z.PHASES and g in GROUPS
        assert 0<=r["absolute"]<1e12 and 0<=r["relative"]<=2.000001
        k=(j,m,v)
        assert k not in data[(s,a,f,b,g)] and j in range(12)and m in (0,1)and v in (0,1)
        for t in LABELS:
            def get(name):return r[t+"_"+name]
            assert 0<=get("tv")<=1.000000001 and 0<=get("words")<=12
            assert all(get(u)in (0,1)for u in ("rival","direct"))and get("direct")+get("rival")<=1
            assert len(get("reply"))==64 and int(get("reply"),16)>=0
            assert -1e10<get("right")<=0 and -1e10<get("other")<=0
            assert abs(get("right")-get("other")-get("gap"))<1e-9
            if g in ("sham","all"):
                lead=t if g=="sham"else LABELS[1-LABELS.index(t)]
                assert (get("direct"),get("rival"),get("reply"))==targets[(s,a,f,j,m,v,lead)]
                if g=="sham":assert get("tv")==r["absolute"]==r["relative"]==0.
        data[(s,a,f,b,g)][k]=r
    assert data
    for s,a in {(k[0],k[1])for k in data}:
        for f in z.FORMS:
            for b in z.PHASES:
                for g in GROUPS:assert len(data[(s,a,f,b,g)])==48
                for k,q in data[s,a,f,b,"sham"].items():
                    r=data[s,a,f,b,"all"][k]
                    for t,u in zip(LABELS,LABELS[::-1]):
                        for col in REL[:-1]:
                            assert r[t+"_"+col]==q[u+"_"+col]==data[s,a,f,"station","sham"][k][u+"_"+col]
    return data


def summary(data):
    out=[]
    med=statistics.median
    for (s,a,f,b,g),part in sorted(data.items()):
        orig=data[s,a,f,b,"sham"]
        got=defaultdict(list)
        for k,p in part.items():
            q=orig[k]
            got["absolute"].append(p["absolute"])
            got["relative"].append(p["relative"])
            got["odds"].append(q["true_gap"]-q["opposite_gap"])
            got["difference"].append(q["true_reply"]!=q["opposite_reply"])
            got["pair"].append(q["true_direct"]*q["opposite_rival"])
            got["donor_both"].append(p["true_rival"]*p["opposite_direct"])
            for t,u,sign,action in (("true","opposite",1,"rival"),("opposite","true",-1,"direct")):
                changed=p[t+"_reply"]!=q[t+"_reply"]
                donor=p[t+"_reply"]==q[u+"_reply"]
                got[t+"_change"].append(changed)
                got[t+"_follow"].append(int(changed and donor and p[t+"_"+action]))
                got[t+"_repair"].append((1-q[t+"_direct"])*p[t+"_direct"])
                got[t+"_spoil"].append(q[t+"_direct"]*(1-p[t+"_direct"]))
                got[t+"_right"].append(p[t+"_direct"])
                got[t+"_odds_effect"].append(sign*(q[t+"_gap"]-p[t+"_gap"]))
                got[t+"_tv"].append(p[t+"_tv"])
        def reduce(field,items):
            if field in ("absolute","relative","odds")or field.endswith(("_tv","_effect")):return med(items)
            return int(sum(items))
        gain=sum(x>0 for x in got["odds"])
        block={k:reduce(k,v)for k,v in got.items()}
        out.append(dict(seed=s,arm=a,format=f,phase=b,group=g,n=len(part),**block,
            positive=gain,signal=int(gain>=32 and block["odds"]>.25),
            carrier=int(min(block["true_follow"],block["opposite_follow"])>=24)))
    return out


def verify():
    targets=expect(rows("carriage_visits"))
    cases=list(map(typed,rows("switchpoint_items")))
    stats=summary(checks(cases,targets))
    posted=list(rows("switchpoint_scores"))
    assert len(posted)==len(stats)
    for got,want in zip(posted,stats,strict=True):
        assert set(got)==set(want)
        for k,v in want.items():
            if isinstance(v,float):assert math.isclose(float(got[k]),v,rel_tol=1e-9,abs_tol=1e-14)
            else:assert got[k]==str(v)
    run=list(rows("switchpoint_runs"))
    assert len(cases)==len(run)*1536 and len(run)>0
    assert len({(q["seed"],q["arm"])for q in run})==len(run)
    for q in run:
        used=[r for r in cases if r["arm"]==q["arm"]and str(r["seed"])==q["seed"]]
        assert len(used)==1536 and mark(used)==q["items"]
        for key in ("parent","original","proof","code","layout","items"):
            assert len(q[key])==64 and int(q[key],16)>=0
    print("SWITCHPOINT",len(run),"frozen fits",len(cases),"paired interventions including controls")


def emit(out):
    import report
    cases,runs=[],[]
    for i in (1,2,3):
        for a in ("before","after"):
            if not (out/f"v2switchpointcheck{i}"/a/"repeat.json").exists():continue
            results,receipt=singles(i,a,out)
            cases.extend(results)
            runs.append(receipt)
    stats=summary(checks(cases,expect(rows("carriage_visits"))))
    for stem,tab in (("items",cases),("scores",stats),("runs",runs)):
        chunk=512
        for j in range(0,len(tab),chunk):
            report.output(f"switchpoint_{stem}_{j//chunk+1:03d}.csv",tab[j:j+chunk])
    verify()
    for x in stats:
        if x["phase"]=="station"and x["format"]=="known"and x["group"]in ("layers","writing","all"):
            print(*[x[k]for k in ("seed","arm","group","difference","pair","true_follow","opposite_follow",
                  "odds","positive","true_odds_effect","true_tv")])


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if sys.argv[1:]==["test"]:verify()
    else:
        assert len(sys.argv)==2
        emit(Path(sys.argv[1]))
