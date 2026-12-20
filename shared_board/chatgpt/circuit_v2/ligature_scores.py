"""Audit each generation before counting it. Private replies never enter a published table."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from ribbon_port import SheetAlphabet
from rollcall_cases import alphabet
from rollcall_scores import verify_pool
from spindle_cases import works,problems,single,control,TYPES
from ligature_run import (config,references,archive,lessons,other,signature,digest,
                          BODIES,TREATMENTS,LONG,CAP,ARMS,KEYS,PANELS,CHECKS,CONDS)
from ligature_cases import OLD,NEW,lock
from ligature_cell import WIDTH,VALUE,SEED,GAIN,THRESHOLD,COUPLING


def examine(out,codec,mask,limit):
    seq=out["ids"]
    ended=out["reason"]=="end"
    assert ended or out["reason"]=="limit"
    assert len(seq)+int(ended)<=limit and ended==(len(seq)<limit)
    assert all(u>=8 and bool(mask[u]) for u in seq)
    assert codec.decode([v-8 for v in seq])==out["text"]
    assert 0<=out["blocked"]<=limit
    return seq+[3]*int(ended)


def inspect(out,base,row,opposite,codec,mask):
    seq=examine(out,codec,mask,CAP)
    target=row["expected"]
    ref=[u+8 for u in codec.encode(target).ids]+[3]
    assert len(ref)<=CAP and all(mask[u] for u in ref)
    assert seq[0]==(base["ids"]+[3])[0]
    n=0
    for x,y in zip(seq,ref):
        if x!=y:
            break
        n+=1
    ok=single(out,target)
    earlier=single(base,target)
    donor=single(out,opposite)
    assert ok+donor<=1
    return dict(correct=ok,raw=int(out["text"]==target and out["reason"]=="end"),
                canonical=int(seq==ref),start=int(n>0),opposite=donor,
                gained=int(ok and not earlier),lost=int(earlier and not ok),
                new_wrong=int(donor and not single(base,opposite)),
                early=int(n<len(ref)-1 and n<len(seq) and seq[n]==3),
                late=int(n==len(ref)-1 and seq!=ref),
                final=int(n>=len(ref)-2),prefix=min(n,len(ref)-1),required=len(ref)-1,
                length=len(out["ids"]),cap=int(out["reason"]=="limit"),blocked=out["blocked"])


def summary(rows):
    assert len(rows) in (12,24,48)
    totals={k:sum(x[k] for x in rows) for k in rows[0]}
    both=sum(a["correct"]*b["correct"] for a,b in zip(rows[::2],rows[1::2],strict=True))
    donors=sum(a["opposite"]*b["opposite"] for a,b in zip(rows[::2],rows[1::2],strict=True))
    return dict(n=len(rows),pairs=both,opposite_pairs=donors,**totals)


def verdict(p,counts):
    primary=p["joined","name","user","prefix"]
    base=p["joined","name","user","muted"]
    other=min(primary["correct"]-p["joined","name","user",k]["correct"] for k in ("last","wrong"))
    delta=primary["correct"]-base["correct"]
    pairs=primary["pairs"]-base["pairs"]
    switched=p["joined","name","user","swap"]["opposite"]-primary["opposite"]
    noinfo=max(p[d,k,"reset","prefix"]["correct"] for d,k in PANELS)
    old=[p[d,k,"user","prefix"] for d in OLD for k in KEYS]
    new=[p[d,"name","user","prefix"] for d in NEW]
    lost=max(v["lost"] for v in old)
    opposite=max(v["new_wrong"] for v in new+old)
    retention=max(100*(counts[k,"muted"]["correct"]-counts[k,"prefix"]["correct"])
                  /counts[k,"muted"]["n"] for k in CHECKS)
    spell=delta>=8 and other>=4 and pairs>=4 and lost<=1 and opposite<=1 and retention<=2.
    practical=primary["correct"]>=40 and min(v["correct"] for v in old)>=20 and noinfo<=1
    return dict(n=48,muted=base["correct"],prefix=primary["correct"],first=primary["start"],
                raw=primary["raw"],delta=delta,advantage=other,pair_gain=pairs,
                donors=switched,old_drops=lost,new_opposites=opposite,control_loss=retention,
                minimum=min(v["correct"] for v in old),reset=noinfo,spell=int(spell),
                transfer=int(switched>=6),practical=int(practical),
                full=int(spell and practical and switched>=6))


def retest(blocks,meta,t,codec,mask):
    assert set(blocks)==set(BODIES)
    rows=list(works())
    tasks={k:[d for d in problems() if d["task"]==k] for k in CHECKS if k not in TYPES}
    tallies=defaultdict(list)
    for k,start,messages in other():
        key=k+"_"+str(start)
        old=blocks["muted"][key]
        assert len(old)==12
        for i,word in enumerate(messages):
            if k in TYPES:
                entry=rows[i]
                assert word==entry[k]
                def good(v):
                    return control(entry,k,v)
            else:
                entry=tasks[k][i+start]
                assert word==entry["prompt"]
                def good(v):
                    return single(v,entry["expected"])
            for treatment in BODIES:
                out=blocks[treatment][key][i]
                sequence=examine(out,codec,mask,LONG)
                assert sequence[0]==(old[i]["ids"]+[3])[0]
                a,b=good(out),good(old[i])
                tallies[k,treatment].append(dict(correct=int(a),lost=int(b and not a),
                                                gained=int(a and not b),cap=int(len(out["ids"])==LONG),
                                                blocked=out["blocked"],length=len(out["ids"])))
    counts={}
    for k in CHECKS:
        for v in BODIES:
            series=tallies[k,v]
            assert len(series)==(12 if k in TYPES else 120)
            counts[k,v]=dict(n=len(series),**{x:sum(q[x] for q in series) for x in series[0]})
            t["checks"].append(dict(**meta,task=k,variant=v,**counts[k,v]))
            for j,item in enumerate(series):
                t["check_items"].append(dict(**meta,task=k,variant=v,i=j,**item))
    return counts


def reduce(panel,blocks,old,cases,meta,codec,mask,t,results):
    deck,k=panel
    assert set(blocks)==set(TREATMENTS) and len(cases)==12
    for treatment in TREATMENTS:
        assert len(blocks[treatment])==8
        for scenario in CONDS:
            group=[]
            field=dict(**meta,deck=deck,role=k,scene=scenario,variant=treatment)
            for j in range(2):
                key=k+str(j)+"_"+scenario
                raw=blocks[treatment][key]
                base=blocks["muted"][key]
                assert len(raw)==len(base)==12
                if deck in OLD:
                    assert base==[a["greedy"] for a in old[deck+"_"+key]]
                if scenario=="reset":
                    assert all(u==raw[0] for u in raw)
                part=[]
                for i,out in enumerate(raw):
                    rec=inspect(out,base[i],cases[i],cases[i^1]["expected"],codec,mask)
                    t["items"].append(dict(**field,form=j,i=i,**rec))
                    group.append(rec)
                    part.append(rec)
                t["questions"].append(dict(**field,form=j,**summary(part)))
            t["panels"].append(dict(**field,**summary(group)))
            results[deck,k,scenario,treatment]=group


def emit():
    tables=defaultdict(list)
    root=report.DATA
    if not (root/"v2ligatureaudit/spindle3.json").is_file():
        return
    doc,aud=references(root)
    codec=alphabet(root)
    pool=verify_pool(root,doc,codec)
    mask=SheetAlphabet(root/"v2books/edition1/alphabet.json").mask
    for key,h in aud.items():
        path=Path("v2ligatureaudit")/(key+".json")
        data=report.read(path)
        c=data["setup"]
        assert h==digest(root/path)
        tables["practice"].append(dict(course=c["course"],seed=c["seed"],pieces=c["pieces"],
            case=c["case"],source=c["raw"]["source"],fragments=data["fragments"],
            names=data["names"],phrases=data["phrases"],seconds=data["seconds"],receipt=h))
    for seed in (1,2,3):
        for arm in ARMS:
            tag=arm+str(seed)
            folder=Path("v2ligature"+tag)
            if not (root/folder).is_dir():
                continue
            ref,old=archive(root,doc,tag)
            meta=dict(arm=arm,seed=seed)
            cfg=config(arm,seed,aud,ref)
            complete=(root/folder/"result.json").is_file()
            if complete:
                s=report.read(folder/"result.json")
                assert s["settings"]==cfg and len(s["parts"])==len(PANELS)+1
            raw={}
            counts=None
            for panel in (*PANELS,("other","checks")):
                name="_".join(panel)
                sub=folder/(name+".json")
                if not (root/sub).is_file():
                    assert not complete
                    continue
                r=report.read(sub)
                data=(root/folder/(name+".private")).read_bytes()
                assert sha256(data).hexdigest()==r["private"] and signature(cfg)==r["settings"]
                receipt=digest(root/sub)
                if complete:
                    assert s["parts"][name]==receipt
                tables["parts"].append(dict(**meta,suite=name,**r,receipt=receipt))
                blocks=json.loads(data)
                if name=="other_checks":
                    assert r["restarts"]==0
                    counts=retest(blocks,meta,tables,codec,mask)
                else:
                    assert r["restarts"]==60
                    reduce(panel,blocks,old,lessons(pool,*panel),meta,codec,mask,tables,raw)
            proof=cfg["proof"]
            detail=dict(state=s["state"],**s["wiring"]) if complete else {}
            tables["settings"].append(dict(**meta,complete=int(complete),signature=signature(cfg),
                case=lock(),parent=proof["sha256"],count=proof["count"],archive=cfg["archive"],
                slots=WIDTH*VALUE,key=WIDTH,added=WIDTH*VALUE+WIDTH+1,fixed_seed=SEED,
                scale=GAIN,threshold=THRESHOLD,prefix_charge=COUPLING,**cfg["code"],**detail))
            panels={k:summary(v) for k,v in raw.items()}
            for scene in CONDS:
                for treat in TREATMENTS:
                    if all((d,"name",scene,treat) in raw for d in NEW):
                        joined=summary([r for d in NEW for r in raw[d,"name",scene,treat]])
                        tables["panels"].append(dict(**meta,deck="joined",role="name",scene=scene,
                                                    variant=treat,**joined))
                        panels["joined","name",scene,treat]=joined
            if complete:
                tables["decisions"].append(dict(**meta,**verdict(panels,counts)))
    print("LIGATURE",len(tables["parts"]),len(tables["items"]),len(tables["decisions"]))
    for k,rows in tables.items():
        step=2400 if k in ("items","check_items","questions") else max(1,len(rows))
        for i in range(0,len(rows),step):
            suffix=("_%02d"%(1+i//step)) if k in ("items","check_items","questions") else ""
            report.output("ligature_"+k+suffix+".csv",rows[i:i+step])


if __name__=="__main__":
    emit()
