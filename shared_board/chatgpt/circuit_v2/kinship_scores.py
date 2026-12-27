"""KINSHIP exact recount. Public tables contain only numerical results for artificial symbols."""
from pathlib import Path
from collections import defaultdict,Counter
import csv,math,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import kinship_cases as z
from kinship_cases import c
import report

def plans(i):
    g=z.make(i)
    return g,z.audit(i,g)


def reference(i,a,name,course):
    hold=z.panels(i,name,course)
    practice=z.flatten(sorted(set(z.chain.from_iterable(course[name]))))
    return dict(zip((*z.SPLITS,"trained"),[*hold,practice],strict=True))


def summarize(codes,rows):
    total=c.tally(rows,codes)
    for key,j in (("short",0),("event",1)):
        wrong=none=other=invalid=0
        for (x,y),v in zip(rows[j::2],codes[j::2],strict=True):
            actor=c.unpack(v)[0]
            if actor!=y[0]:
                wrong+=1
                if actor>=9:invalid+=1
                elif actor in x[:4:2]:other+=1
                else:none+=1
        assert wrong==none+other+invalid
        total.update({key+"_absent":none,key+"_other":other,key+"_invalid":invalid})
    return total


def derive(t):
    tags=lambda v:(int(v["seed"]),v["arm"],v["course"])
    d=defaultdict(list)
    for j,row in enumerate(t["batches"]):
        data=d[(*tags(row),row["panel"])]
        assert len(data)==int(row["group"])*16
        data.extend(int(row["u"+str(n)])for n in range(16))
    params={}
    book={}
    raw=defaultdict(list)
    for v in t["steps"]:
        raw[tags(v)].append({k:int(v[k])for k in
            ("step","practice","monitor","floor","monitor_who","monitor_scene")})
    out=defaultdict(list)
    pair={}
    for fit in t["runs"]:
        i,a,g=key=tags(fit)
        assert key not in pair
        assert i in (1,2,3)and a in ("rc","gru")and g in z.VERSIONS
        shape=int(fit["params"]),int(fit["state"])
        assert shape==((21664,128)if a=="rc"else(21920,64))
        assert all(len(fit[k])==64 for k in ("start","final","config","course_hash","code","exam","repeat","train"))
        assert float(fit["gap"])<=1.e-5
        if i not in book:book[i]=plans(i)
        task,summary=book[i]
        assert fit["course_hash"]==c.seal(summary)
        assert int(fit["groups"])==summary[g]["groups"]
        assert fit["timing"]==summary[g]["order"]
        keep=fit["start"],fit["timing"],fit["course_hash"]
        if (i,a)in params:assert params[i,a]==keep
        else:params[i,a]=keep
        label=dict(seed=i,arm=a,course=g)
        result={}
        for p,x in reference(i,a,g,task).items():
            codes=d[(*key,p)]
            result[p]=summarize(codes,x)
            out["panels"].append(dict(**label,split=p,**result[p]))
            if p=="independent":
                pair[key]=[int(c.unpack(codes[j])==x[j][1]and c.unpack(codes[j+1])==x[j+1][1])
                            for j in range(0,len(x),2)]
                assert sum(pair[key])==result[p]["both"]and len(pair[key])==1944
        history=raw[key]
        assert history[-1]["monitor"]==result["monitor"]["hit"]
        assert history[-1]["practice"]==result["practice"]["hit"]
        marks=z.marks(history,result)
        out["results"].append(dict(**label,**marks,observed=result["independent"]["both"],
                          n=1944,absent=result["independent"]["event_absent"],
                          groups=result["independent"]["groups"],taught=result["trained"]["hit"],
                          examples=2*result["trained"]["den"]))
    assert len(pair)*5==len(d)>0 and set(pair)==set(raw)
    for i,a,g in sorted(pair):
        other=i,a,"islands"
        if g=="islands"or other not in pair:continue
        changes=Counter(zip(pair[other],pair[i,a,g],strict=True))
        positive,negative=changes[0,1],changes[1,0]
        out["comparison"].append(dict(seed=i,arm=a,course=g,n=1944,both=changes[1,1],neither=changes[0,0],
               repair=positive,spoil=negative,delta=positive-negative,preference=int(5*(positive-negative)>=1944)))
    return out


def emit():
    import kinship_run as r
    t=defaultdict(list)
    for i in (1,2,3):
        task,summary=plans(i)
        assert c.seal(summary)==r.PINS[i-1]
        for a in ("rc","gru"):
            pilot=r.site(Path(),1,a,"mixed")/"pilot.json"
            pre=report.read(pilot)
            assert pre["allow"]and pre["projected"]<=7200
            if i==1:t["pilots"].append(dict(arm=a,config=c.seal(pre["config"]),elapsed=pre["seconds"],
                      projected=pre["projected"],network=pre["model"],gap=pre["sample"]["gap"]))
            for g in z.VERSIONS:
                d=r.site(Path(),i,a,g)
                label=dict(seed=i,arm=a,course=g)
                exists=lambda f:(report.DATA/d/f).is_file()
                steps=[j for j in c.SAVES if exists(f"step{j}.json")]
                assert steps==list(c.SAVES)[:len(steps)]
                if steps:t["attempts"].append(dict(**label,at=steps[-1],fit=int(exists("fit.json")),
                    exam=int(exists("exam.json")),repeat=int(exists("repeat.json"))))
                if not exists("repeat.json"):continue
                assert len(steps)==8
                fit=report.read(d/"fit.json")
                cfg=fit["config"]
                assert cfg["seed"]==i and cfg["arm"]==a and cfg["version"]==g and cfg["summary"]==summary[g]
                assert cfg["script"]==r.scripts()==pre["config"]["script"]
                assert fit["pilot"]==report.FILES[pilot.as_posix()] and len(fit["tape"])==10
                assert len(fit["curve"])==321 and len(fit["seconds"])==320
                for j in steps:
                    k=report.read(d/f"step{j}.json")
                    assert k["step"]==j and k["config"]==c.seal(cfg)
                    assert k["curve"]==c.seal(fit["curve"][:1+j//100])
                    assert k["file"]==r.sha(report.DATA/d/f"step{j}.pt")
                    t["snapshots"].append(dict(**label,**k))
                e,b=[report.read(d/(mode+".json"))for mode in ("exam","repeat")]
                proof=e["proof"]
                assert proof==b["proof"]and e["config"]==b["config"]==cfg
                assert proof["original"]==report.FILES[(d/"fit.json").as_posix()]and proof["replay"]==c.seal(fit["tape"])
                checks=proof["checks"]
                sources=reference(i,a,g,task)
                for name,x in sources.items():
                    codes=proof["cases"][name]
                    assert proof["counts"][name]==c.tally(x,codes)
                    assert len(x)==len(codes)
                    for j in range(0,len(codes),16):
                        t["batches"].append(dict(**label,panel=name,group=j//16,
                                    **{"u"+str(k):v for k,v in enumerate(codes[j:j+16])}))
                assert proof["decision"]==z.marks(fit["curve"],proof["counts"])
                for j,log in enumerate(fit["curve"]):
                    t["steps"].append(dict(**label,**log,time=fit["seconds"][j-1]if j else 0.))
                t["runs"].append(dict(**label,course_hash=c.seal(summary),groups=summary[g]["groups"],
                     params=cfg["params"],state=cfg["state"],config=c.seal(cfg),timing=summary[g]["order"],
                     start=cfg["net"],final=k["net"],code=c.seal(cfg["script"]),train=proof["original"],
                     replay=proof["replay"],offset=fit["offset"],seconds=sum(fit["seconds"]),
                     elapsed=fit["elapsed"],tested=e["elapsed"]+b["elapsed"],gap=checks["gap"],
                     exam=report.FILES[(d/"exam.json").as_posix()],repeat=report.FILES[(d/"repeat.json").as_posix()]))
    if t["runs"]:t.update(derive(t))
    for name,ls in t.items():
        for j in range(0,len(ls),540):
            report.output(f"kinship_{name}_{1+j//540:03d}.csv",ls[j:j+540])
    print("KINSHIP",len(t["runs"]),len(t["attempts"]),"attempts and",len(t["batches"]),"numeric groups")


def read(field):
    rows=[]
    for p in sorted((report.HERE/"metrics").glob(f"kinship_{field}_???.csv")):
        with p.open(newline="",encoding="utf8")as f:rows.extend(csv.DictReader(f))
    return rows


def test():
    t={k:read(k)for k in ("runs","steps","batches")}
    assert 1<=len(t["runs"])<=18
    for k,ls in derive(t).items():
        assert [{key:str(v)for key,v in row.items()}for row in ls]==read(k)
    print("KINSHIP",len(t["runs"]),"endpoints",16*len(t["batches"]),"replies")


def fixture():
    # Independent recount with deliberately reversed names. Exercise all splits without a model.
    for i in range(1,4):
        courses,summary=plans(i)
        for g in z.VERSIONS:
            for name,rows in reference(i,"rc",g,courses).items():
                correct=[sum(v*34**j for j,v in enumerate(y))for q,y in rows]
                wrong=[v+q[0]+q[2]-2*y[0]for v,(q,y)in zip(correct,rows,strict=True)]
                assert summarize(correct,rows)["both"]==len(rows)//2
                miss=summarize(wrong,rows)
                assert miss["both"]==0 and miss["event_other"]==len(rows)//2==miss["action_item"]
    print("KINSHIP fixtures, 9 schedules verified")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if sys.argv[1:]==["emit"]:emit()
    elif sys.argv[1:]==["test"]:test()
    else:assert sys.argv[1:]==["check"];fixture()
