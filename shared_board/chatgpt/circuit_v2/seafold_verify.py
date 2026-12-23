"""SEAFOLD. Verify local or returned *data*, without importing worker code.

Only fixed relative names are opened, never tar members, pickle or raw logs.
Regenerate teacher arrays and questions. Decode after the returned trajectory
has been checked. Treat the worker receipt as evidence, not remote attestation.
"""
from pathlib import Path
import sys
import json
import math
import hashlib
import re
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import seafold_wire as w
import seafold_pack as kit
import seafold_read as policy
import incharacter_grade as grade
import incharacter_cases as c


def checked(path,limit=1000000):
    assert path.is_file() and path.resolve()==path and not path.is_symlink()
    assert path.stat().st_size<=limit
    return path


def word(x):
    assert type(x)==str and re.fullmatch("[a-f0-9]{64}",x)
    return x


def sane(x):
    assert type(x)in(int,float) and math.isfinite(x) and x>=0.
    return x


def validate_inputs(root,h,i,load=w.read):
    cfg=load(checked(root/"manifest.json"))
    assert (cfg["seed"],cfg["plan"],cfg["alphabet"],cfg["probes"])==(i,w.PLAN,w.ALPHABET,w.PROBES)
    assert cfg["source"]==w.code() and cfg["weights"]in ("random",w.PARENTS[i-1])
    pair,y,_,meta=kit.course.generate(h,i)
    def hashed(z):
        return hashlib.sha256(np.asarray(z,dtype="<i2").tobytes()).hexdigest()
    assert cfg["synthetic"]==meta and cfg["data"]["supervision.i16"]==hashed(y)
    for idx,k in enumerate(w.COURSES):
        assert cfg["data"][k+".i16"]==hashed(pair[idx])
    q=kit.prompts(h,i)
    expected=hashlib.sha256(json.dumps(q,sort_keys=True,allow_nan=False).encode()).hexdigest()
    assert cfg["data"]["queries.json"]==expected
    return cfg,q["legal"]


def training(stage,info,seal,arm,kind,device,load=w.read):
    pre,run=(load(checked(stage/(name+".json"))) for name in ("pre","fit"))
    cfg=pre["method"]
    split=1 if kind=="timing" else 60
    finish=11 if kind=="timing" else w.STEPS
    assert cfg==run["method"] and (cfg["input"],cfg["seed"],cfg["course"])==(seal,info["seed"],arm)
    assert cfg["device"]==device and cfg["setup"]==kind and cfg["split"]==split
    assert (cfg["total"],cfg["editable"],cfg["ticks"],cfg["batch"],cfg["steps"])==(
           w.AMOUNT,w.CHANGE,w.TICKS,w.BATCH,w.STEPS)
    if info["weights"]!="random":
        assert cfg["parent"]==info["weights"]
    assert [pre["saved"],run["saved"]]==[split,finish]
    assert pre["updates"][-10:]==run["updates"][:10]
    for k in ("checkpoint","anchor","witness"):
        assert word(pre[k])==word(run[k])
    for s,a,b in ((pre,1,split+10),(run,split+1,finish)):
        assert (s["first"],s["last"])==(a,b)
        assert len(s["seconds"])==len(s["updates"])==b-a+1
        assert sane(s["wall"])+.001>=sane(s["ready"])+sum(map(sane,s["seconds"]))
        assert word(s["trained"])!=word(cfg["original"])
        for j,row in enumerate(s["updates"],a):
            assert row["step"]==j and 0<=row["exact"]<=w.BATCH
            sane(row["loss"])
            sane(row["norm"])
            word(row["words"])
    saved=checked(stage/"editable.f32",4*w.CHANGE)
    assert saved.stat().st_size==4*w.CHANGE and w.digest(saved)==run["trained"]
    assert np.isfinite(np.fromfile(saved,dtype="<f4")).all()
    return pre,run


def decode(source,tokenizer,mask,budget):
    assert set(source)=={"ids","bad","start","end"}
    word(source["start"])
    word(source["end"])
    assert len(source["ids"])==len(source["bad"])==policy.N
    assert len(set(map(len,source["ids"])))==1
    for seq,blocked in zip(source["ids"],source["bad"],strict=True):
        assert 0<len(seq)<=budget
        assert all(type(k)==int and (k==-1 or 0<=k<4096 and mask[k])for k in seq)
        assert type(blocked)==int and 0<=blocked<=len(seq)
        if 3 in seq:
            limit=seq.index(3)
            assert all(v==-1 for v in seq[limit+1:]) and blocked<=limit+1
            ids=seq[:limit]
            reason="end"
        else:
            assert len(seq)==budget
            ids=seq
            reason="limit"
        assert all(8<=j<4096 for j in ids)
        row=dict(ids=ids,blocked=blocked,reason=reason,
                 text=tokenizer.decode([k-8 for k in ids]))
        grade.verify(row,budget)
        yield row


def exam(stage,info,h,seal,kind,mask,load=w.read):
    a,b=(load(checked(stage/(k+".json")))for k in ("exam","replay"))
    for s in (a,b):
        assert sane(s["wall"])>=sane(s["setup"])
    r=a["proof"]
    assert r==b["proof"] and r["scheme"]==seal and r["fields"]==28197 and r["steps"]>0
    word(r["final"])
    word(r["start"])
    word(r["clock"])
    if info["weights"]!="random":
        assert r["start"]==info["weights"]
    if stage.name.endswith("_frozen"):
        assert r["final"]==r["start"]
    else:
        assert r["final"]!=r["start"]
    short=kind=="timing"
    assert short or info["weights"]!="random"
    tests=policy.EXAM[:1] if short else policy.EXAM
    assert sorted(r["results"])==sorted(policy.part(z)for z in tests)
    tok=kit.Tokenizer.from_file(str(h/"v2books/edition1/alphabet.json"))
    corpus=None if short else grade.corpus(info["seed"])
    items=[]
    ordinary=[]
    for k in tests:
        path=checked(stage/policy.part(k))
        assert r["results"][path.name]==w.digest(path)
        raw=load(path)
        f,t,g=k
        stem=f=="retained"
        if not stem:
            word(raw.pop("account"))
        names={"job","sample"} if short else (set(map(str,range(4))) if stem else {
              "job","tool","effect","story","instant","interruption","delayed","reset"})
        assert set(raw)==names
        data={key:list(decode(x,tok,mask,dict(story=c.BUDGET,sample=16).get(key,c.BRIEF)))
                 for key,x in raw.items()}
        for l in range(policy.N):
            j=g*policy.N+l
            if short:
                continue
            if stem:
                ordinary.extend(grade.practice_checks([data[str(num)][l]for num in range(4)],j))
            else:
                items.append(grade.mark(corpus,f,j,t,{u:v[l] for u,v in data.items()}))
    return a,b,items,ordinary,([]if short else grade.summary(items,ordinary))


def verify(h,p,v,kind,device,load=w.read):
    i=load(checked(p/"manifest.json"))["seed"]
    cfg,mask=validate_inputs(p,h,i,load)
    seal=w.digest(p/"manifest.json")
    stage=p/(kind+"_"+v)
    history={}
    if v!="frozen":
        pre,fit=training(stage,cfg,seal,v,kind,device,load)
        history=dict(prepare=pre["wall"],fit=fit["wall"],receipt=fit["witness"],updates=fit["last"],
                 first=pre["updates"][0]["loss"],last=fit["updates"][-1]["loss"],
                 update_time=sum(fit["seconds"])/len(fit["seconds"]),model=fit["trained"])
    early,repeat,items,retained,summary=exam(stage,cfg,h,seal,kind,mask,load)
    q=early["proof"]
    result=dict(seed=i,hardware=device,mode=kind,arm=v,setup=seal,source=q["start"],words=q["final"],
        generation=early["wall"],again=repeat["wall"],ticks=q["steps"],state=q["fields"],
        net=w.AMOUNT,touched=0 if v=="frozen" else w.CHANGE,clock=q["clock"],proof=w.stamp(q),**history)
    return dict(verified=result,items=items,controls=retained,summary=summary)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    h=Path(sys.argv[1]).resolve()
    assert re.fullmatch(r"v2seafold[a-z0-9]{1,34}",sys.argv[2])
    result=verify(h,h/sys.argv[2],*sys.argv[3:])
    print(result["verified"])
    for row in result["summary"]:
        print({name:row[name] for name in ("form","all_success","all_short_all","instant","delayed","all_complete")})
