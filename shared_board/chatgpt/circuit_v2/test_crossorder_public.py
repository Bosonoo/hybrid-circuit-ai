"""Check CROSSORDER from the public CSVs without torch, language data or a trained writer."""
from pathlib import Path
from collections import defaultdict
from csv import DictReader
import argparse
import sys
import math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import crossorder_cases as task

HERE=Path(__file__).resolve().parent/"metrics"
IDS=("writer","seed","course")
META=(*IDS,"closed","replayed")


def load(kind):
    result=[]
    files=sorted(HERE.glob("crossorder_"+kind+"_*.csv"))
    for i,p in enumerate(files,1):
        assert p.name=="crossorder_"+kind+"_%02d.csv"%i
        with p.open(encoding="utf8",newline="") as f:
            piece=list(DictReader(f))
        assert 1<=len(piece)<=1000 and (i==len(files) or len(piece)==1000)
        result.extend(piece)
    return result


def index(kind,cols=IDS):
    dest=defaultdict(list)
    for r in load(kind):
        dest[tuple(r[k] for k in cols)].append(r)
    return dest


def strip(row,omit=META):
    return {k:int(v) if v.removeprefix("-").isdigit() and len(v)<16 else v
            for k,v in row.items() if k not in omit}


def old_scores(rows):
    assert [(x["draw"],x["j"]) for x in rows]==[(d,j) for d in range(2) for j in range(12)]
    out={k:sum(row[k] for row in rows) for k in rows[0] if k not in ("proof","draw","j")}
    for r in rows:
        assert r["ready"]==r["screen"]*r["name"]*r["object"]
        assert r["complete"]==r["ready"]*r["role"]*r["late_item"]*r["any_job"]*r["any_item"]
        assert r["long_done"]==int(r["words"]>=1200 and r["stopped"])
        assert r["stopped"] or r["pieces"]==4096
    for field,name,gate in (("complete","strict_pairs","strict"),("ready","both","gate")):
        pairs=sum(rows[j][field]*rows[j+12][field]*rows[j]["different"] for j in range(12))
        out[name]=pairs
        out[gate]=int(out[field]>=16 and pairs>=6)
    return dict(out,n=len(rows))


def learning():
    decks=load("decks")
    assert [r["seed"] for r in decks]==list("123")
    for d in decks:
        assert d["questions"]==task.lock() and d["front"]!=d["either"]
        assert int(d["answer_ticks"])<int(d["active"])<=16*240*96
        assert int(d["maximum"])<=96 and (d["reversed"],d["held_overlap"])==("1920","0")
        assert [int(d[k]) for k in task.REQUESTS]==[1920,960,960]
    steps=index("steps",(*IDS,"phase"))
    gradients=index("gradients",(*IDS,"phase"))
    refs=index("updates",(*IDS,"phase"))
    cfg=index("training")
    assert steps.keys()==gradients.keys()==refs.keys()
    verified=0
    for key,setup in cfg.items():
        c,=setup
        d=decks[int(key[1])-1]
        assert c["inputs"]==d[key[-1]] and d["data"]==c["data"] and d["lock"]==c["lock"]
        assert c["extra"]=="0" and c["changed"]==str(213504 if key[0]=="onceballadlarge" else 115200)
        assert (c["steps"],c["batch"],c["ticks"],c["state"])==("240","16","96","128")
        for k,start,end,save in (("pre",1,70,60),("fit",61,240,240)):
            x=(*key,k)
            if x not in refs:
                if k=="pre":
                    assert (*key,"fit") not in refs
                continue
            doc,=refs[x]
            assert c["settings"]==doc["settings"] and doc["initial"]!=doc["trained"]
            assert int(doc["n"])==10*16*96 and int(doc["saved"])==save
            assert len(steps[x])==int(doc["updates"])==end-start+1
            assert doc["start_loss"]==steps[x][0]["loss"] and doc["end_loss"]==steps[x][-1]["loss"]
            for number,row in enumerate(steps[x],start):
                assert int(row["step"])==number
                assert math.isclose(float(row["rate"]),.0005*min(1,number/20)*(
                   .1+.45*(1+math.cos(math.pi*max(0,(number-20)/220)))),rel_tol=1e-10)
                losses=[float(row[q]) for q in task.REQUESTS]
                assert all(math.isfinite(y) and y>=0 for y in [*losses,float(row["norm"])])
                assert math.isclose(float(row["loss"]),(2*losses[0]+losses[1]+losses[2])/4,
                                    rel_tol=1e-5,abs_tol=1e-6)
            for t in (1,60,61,70,240):
                if start<=t<=end:
                    gs={r["parameter"]:float(r["norm"]) for r in gradients[x] if int(r["step"])==t}
                    assert min(gs["send.weight"],gs["contacts.weight"])>0
            if k=="fit":
                earlier=(*key,"pre")
                pre,=refs[earlier]
                assert all(pre[name]==doc[name] for name in
                    ("proof","actions","frozen","initial","restart","settings"))
                assert [strip(r,("phase",)) for r in steps[x][:10]]==[strip(r,("phase",)) for r in steps[earlier][-10:]]
                verified+=1
    assert all(t[:3] in cfg for t in refs)
    return verified


def behaviour():
    settings=index("settings")
    responses=index("responses")
    panels=index("panels")
    pairs=index("pairs")
    totals=index("totals")
    stories=index("stories")
    retention=index("retention")
    outcome=index("comparison")
    runs=defaultdict(dict)
    repeated=0
    assert stories.keys()==retention.keys()==pairs.keys()==totals.keys()
    assert retention.keys()<=responses.keys()<=settings.keys() and responses.keys()==panels.keys()
    for key,items in settings.items():
        meta,=items
        assert meta["question"]==task.lock()
        assert bool(int(meta["closed"]))==(key in retention)
        assert (meta["short"],meta["initial"],meta["full"])==("16","160","4096")
        assert int(meta["replayed"])<=int(meta["closed"])
        rows=[strip(r) for r in responses.get(key,[])]
        assert len(rows)==24*len(panels.get(key,[]))
        by={}
        for l,p in enumerate(panels.get(key,[])):
            batch=rows[24*l:24*l+24]
            assert task.signature(batch)==p["marks"]
            u,k,r=[batch[0][t] for t in ("form","request","order")]
            assert (u,k,r) in task.PANELS and task.title((u,k,r))==p["panel"]
            assert by.setdefault((u,r),p["account"])==p["account"]
            for m,w in enumerate(batch):
                assert (w["form"],w["request"],w["order"],w["draw"],w["j"])==(u,k,r,m//12,m%12)
                if k=="story":
                    assert w["success"]==w["job"]*w["item"]
                elif w["success"]:
                    assert w["stopped"]==w["folded"]==w["only"]==w["contains"]==1
        if key not in retention:
            continue
        status,=retention[key]
        assert status["short_data"]==task.signature(rows)
        assert bool(status["replay"])==bool(int(meta["replayed"]))
        t,z=task.pairs(rows)
        assert t==[strip(x) for x in totals[key]] and z==[strip(x) for x in pairs[key]]
        assert task.signature(z)==status["paired"]
        values=old_scores([strip(x) for x in stories[key]])
        assert all(v==int(status[k]) for k,v in values.items())
        runs[key[:2]][key[2]]=dict(totals=t,retention=values)
        repeated+=int(meta["replayed"])
    count=0
    for base,arms in runs.items():
        if len(arms)==3:
            complete=int(all(int(settings[(*base,k)][0]["replayed"]) for k in task.LEVELS))
            for result in task.compare(arms):
                row,=outcome[(*base,result["course"])]
                assert strip(row,IDS[:2])==dict(**result,all_replayed=complete)
                count+=1
    assert count==len(outcome)
    print("Behaviour",sum(map(len,responses.values())),"responses",len(retention),"old sets",
          repeated,"replayed",count//3,"comparisons")


def synthetic():
    rows=[dict(form=u,order=r,request=k,j=j,draw=d,success=1)
          for u,k,r in task.PANELS for d in (0,1) for j in range(12)]
    t,p=task.pairs(rows)
    assert len(p)==144 and all(out["gate"]==1 for out in t)
    refs={w:24 for w in task.WRITING}
    arms={a:dict(totals=t,retention=dict(refs,n=24)) for a in task.LEVELS}
    arms["either"]["retention"]["ready"]=23
    for r in rows:
        if r["form"] in task.HOLD and r["request"]=="story" and r["order"]==1 and r["j"] in (0,1):
            r["success"]=0
    arms["front"]["totals"],_=task.pairs(rows)
    assert not arms["front"]["totals"][-1]["gate"]
    assert not task.compare(arms)[2]["passed"]
    arms["either"]["retention"]["ready"]=24
    assert task.compare(arms)[2]["advantage"]


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--public",action="store_true")
    args=parser.parse_args()
    assert not sys.flags.optimize
    synthetic()
    if args.public:
        print("Learning",learning(),"verified restarted fits")
        behaviour()
    print("CROSSORDER public tests passed")
