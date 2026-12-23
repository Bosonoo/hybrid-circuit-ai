"""KNOTWORK. Recount only stored records. No model loading or sampled text here."""
from pathlib import Path
import sys
import math
import numpy as np
from hashlib import sha256
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import knotwork_cases as c


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def count(a):
    return int(a.sum())


def describe(ok,ids,tgt,ended,ties,peak):
    assert ok.shape==(24,4,3)
    donor=tgt[:,[1,0,3,2],:]
    def n(a):return count(a.all((1,2)))
    return dict(job=count(ok[:,:,0]),tool=count(ok[:,:,1]),effect=count(ok[:,:,2]),
        together=count(ok.all(2)),whole=n(ok),answers=count(ok),main=count(peak==tgt),
        tie=count(ties),missing=count(~ended),invalid=count(ids<0),
        donor=n((ids==donor)&~ties),wrong_task=count(((ids==np.roll(tgt,1,2))|
                 (ids==np.roll(tgt,-1,2)))&~ok&(ids>=0)))


def bits(a):
    return sum(int(v)<<k for k,v in enumerate(a.reshape(-1)))


def emit():
    h=report.DATA.resolve()
    load=lambda p:report.read(p.relative_to(h))
    fits,updates,items,summary,gates,contact=[],[],[],[],[],[]
    for i in (1,2,3):
        p=h/("v2knotwork"+str(i))
        if not (p/"settings.json").exists():continue
        cfg=load(p/"settings.json")
        info,arrays,gold,_=c.material(h,i)
        assert all(cfg[k]==v for k,v in info.items())
        assert all(digest(Path(__file__).with_name(k+".py"))==v for k,v in cfg["files"].items())
        assert cfg["seed"]==i and cfg["steps"]==360 and cfg["arms"]==list(c.ARMS)
        mark=digest(p/"settings.json")
        complete=(p/"result.json").is_file()
        restart=(p/"restart.json").is_file()
        if complete:
            results=load(p/"result.json")
            assert set(results)==set(c.ARMS)
        if restart:
            assert load(p/"restart.json")==dict(settings=mark,result=digest(p/"result.json"))
        letters=arrays[5]
        last=int((letters>=0).sum(1).max())
        bank={tuple(v):k for k,v in enumerate(letters[:,:last+1])}
        assert len(bank)==len(letters)
        contact.extend(dict(seed=i,word=b,pattern=" ".join(map(str,a)))for a,b in bank.items())
        blobs={}
        start=None
        for arm in c.ARMS:
            src=p/(arm+".json")
            if not src.is_file():
                assert not complete
                continue
            r=load(src)
            assert r["settings"]==mark and r["model"]==digest(p/(arm+".npz"))
            assert not complete or results[arm]==digest(src)
            if arm!="gru":
                if start is None:start=r["source"]
                assert start==r["source"]
            key=dict(seed=i,arm=arm)
            fits.append(dict(**key,complete=int(complete),replay=int(restart),parameters=r["weights"],
                values=r["capacity"],words=cfg["words"],contact=r["qa"]["channels"],pieces=last,
                error=r["qa"]["numerical"],train=r["train"],test=r["seconds"],initial=r["source"],
                final=r["learned"],packet=r["model"],setup=mark,witness=digest(src),**{k:cfg[k]for k in
                ("training","held","alphabet","input","stream","targets","different","forms","lexicon")}))
            assert len(r["updates"])==360 and r["updates"][-1]["after"]==r["learned"]
            for j,d in enumerate(r["updates"]):
                assert d["update"]==j+1 and math.isfinite(d["risk"]+d["grad"])
                updates.append(dict(**key,**d))
            assert set(r["exam"])==({"active","one","exchange"}if arm in ("uniform","recent")else {"active"})
            for way,v in r["exam"].items():
                assert len(v)==4*len(c.PANELS)
                for b,form in enumerate(c.PANELS):
                    blocks=[v[form+str(j)]for j in range(4)]
                    def field(k):return np.concatenate([x[k]for x in blocks])
                    pred=field("pred")
                    assert pred.shape==(288,last+1)
                    shape=24,4,3
                    target=gold[288*b:288*(b+1)].reshape(shape)
                    ids=np.array([bank.get(tuple(k),-1)for k in pred]).reshape(shape)
                    peak=field("peak").reshape(shape)
                    tie=field("tie").astype(bool).reshape(shape)
                    end=(pred==3).any(1).reshape(shape)
                    assert not ((ids>=0)&~end).any()
                    ok=(ids==target)&~tie
                    meta=dict(**key,way=way,form=form)
                    stats=describe(ok,ids,target,end,tie,peak)
                    summary.append(dict(**meta,**stats,mean_first=float(field("confidence").mean()),
                         mean_gap=float(field("gap").mean())))
                    def codes(a):return " ".join(str(v)for v in a.reshape(-1))
                    for j in range(24):
                        items.append(dict(**meta,group=j,target=codes(target[j]),actual=codes(ids[j]),
                            activity=codes(peak[j]),tie=bits(tie[j]),ended=bits(end[j]),exact=bits(ok[j])))
                    blobs[arm,way,form]=(ok,stats)
        if not complete:continue
        for arm in ("uniform","recent"):
            cache={}
            for form in c.PANELS:
                def take(a,way="active"):return blobs[a,way,form]
                z,s=take(arm)
                u,b=take("uniform")
                w,q=take("recent")
                pool=take("pool" if arm=="recent" else "uniformpool")[1]
                mis=take("mispaired" if arm=="recent" else "uniformbad")[1]
                one=take(arm,"one")[1]
                e=dict(seed=i,arm=arm,form=form,whole=s["whole"],
                    one=one["whole"],exchanged=take(arm,"exchange")[1]["donor"],
                    pooled=pool["whole"],matched_wrong=mis["whole"],plain=take("gru")[1]["whole"],
                    recent_minus_uniform=q["whole"]-b["whole"],
                    answers=s["answers"],wrong_answers=mis["answers"],
                    repairs=count(z&~u),spoiled=count(~z&u),
                    better=int(s["whole"]>=8+max(pool["whole"],mis["whole"])))
                cache[form]=e
            a=cache["common"]
            ready=restart and a["whole"]>=20 and cache["novel"]["whole"]>=16
            ready=ready and a["whole"]>=blobs["uniform","active","common"][1]["whole"]-2
            ready=ready and a["better"]and cache["novel"]["better"]
            ready=ready and min(cache[k]["whole"]for k in ("specific","front"))>=16
            lead=all(cache[k]["recent_minus_uniform"]>=4 for k in ("specific","front"))
            attach=restart and a["answers"]>=.8*288 and a["answers"]-a["wrong_answers"]>=.15*288
            gates.extend(dict(**r,passed=int(bool(ready)and(arm=="uniform"or lead)),
                  lead=int(lead),integration=int(attach),replay=int(restart))for r in cache.values())
    for name,rows,n in (("fits",fits,100),("updates",updates,3500),("items",items,3600),
                         ("totals",summary,1000),("gates",gates,100),("contact",contact,500)):
        for b in range(0,len(rows),n):
            file="knotwork_%s_%02d.csv"%(name,1+b//n)
            report.output(file,rows[b:b+n])
            assert (report.HERE/"metrics"/file).stat().st_size<950000
    print("KNOTWORK",len(fits),len(updates),len(items),len(summary),len(gates))


if __name__=="__main__":emit()
