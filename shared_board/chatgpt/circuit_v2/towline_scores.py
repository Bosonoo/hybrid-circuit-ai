"""TOWLINE, aggregate only from verified result files. No generated prose or private IDs."""
import sys
import json
from hashlib import sha256
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import towline_cases as c
import report

SHAPE=(2,2,24,4,3)


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def counts(pred,tgt):
    assert pred.shape==tgt.shape==(24,4,3)
    hit=pred==tgt
    exact=hit.all(1)
    pair=pred[:,:,[0,1]]==tgt[:,:,[0,1]]
    low=lambda v:int(v.sum())
    return dict(job=low(hit[:,:,0]),tool=low(hit[:,:,1]),effect=low(hit[:,:,2]),
        together=low(hit.all(2)),job4=low(exact[:,0]),tool4=low(exact[:,1]),effect4=low(exact[:,2]),
        pair=low(pair.all((1,2))),full=low(exact.all(1)),
        job_fixed=low((pred[:,:,0]==pred[:,:1,0]).all(1)),
        tool_fixed=low((pred[:,:,1]==pred[:,:1,1]).all(1)))


def emit():
    h=report.DATA.resolve()
    marks,steps,totals,items,gates=[],[],[],[],[]
    load=lambda p:report.read(p.relative_to(h))
    for i in (1,2,3):
        p=h/("v2towline"+str(i))
        if not (p/"settings.json").is_file():continue
        cfg=load(p/"settings.json")
        info,arrays=c.data(i)
        assert cfg["seed"]==i and all(cfg[k]==info[k]for k in ("alphabet","training","held","moved"))
        assert all(v==digest(Path(__file__).with_name(k+".py"))for k,v in cfg["sources"].items())
        touched=digest(p/"settings.json")
        done=(p/"result.json").is_file()
        repeated=(p/"restart.json").is_file()
        if done:
            checked=load(p/"result.json")
            assert set(checked)==set(c.ARMS)
        if repeated:
            assert load(p/"restart.json")==dict(result=digest(p/"result.json"),settings=touched)
        gold=arrays[-1].reshape(SHAPE)
        keep={}
        init=None
        for arm in c.ARMS:
            q=p/(arm+".json")
            if not q.is_file():
                assert not done
                continue
            r=load(q)
            if done:assert digest(q)==checked[arm]
            assert r["settings"]==touched and digest(p/(arm+".npz"))==r["packet"]
            assert r["updates"][-1]["step"]==cfg["steps"]==360 and r["updates"][-1]["signature"]==r["model"]
            if arm!="gru":
                if init is None:init=r["initial"]
                assert init==r["initial"]
            key=dict(seed=i,arm=arm)
            marks.append(dict(**key,settings=touched,result=digest(q),complete=int(done),replay=int(repeated),
                **{k:v for k,v in cfg.items()if k not in ("sources","seed")},
                **{k:v for k,v in r.items()if k not in ("updates","answers","settings","training")},
                seconds=r["training"]))
            for k,v in enumerate(r["updates"]):steps.append(dict(**key,**v))
            pred={name:np.asarray(data["ids"],dtype=int).reshape(SHAPE)for name,data in r["answers"].items()}
            assert all((v>=0).all()and(v<cfg["contacts"]).all()for v in pred.values())
            if arm!="gru":
                assert (pred["exchange"]==pred["ordinary"][:,:,:,[1,0,3,2]]).all()
                assert np.array_equal(pred["ordinary"][:,0],pred["ordinary"][:,1])
                if arm=="pool":assert np.array_equal(pred["erase"],pred["ordinary"])
            for label,data in pred.items():
                for n,form in enumerate(c.FORMS):
                    for rot in range(2):
                        view=dict(**key,form=form,reversed=rot,branch=label)
                        target=gold[n,rot]
                        asked=target
                        if label=="exchange":asked=asked[:,[1,0,3,2]]
                        correct=counts(data[n,rot],asked)
                        prior=counts(pred["ordinary"][n,rot],asked)
                        shift=correct["pair"]-prior["pair"]
                        assert label=="exchange" or shift==0 or label in ("erase","single")
                        entry=dict(**view,**correct,change=shift)
                        keep[form,rot,arm,label]=entry
                        totals.append(entry)
                        for j in range(24):
                            pack=lambda z:"_".join(map(str,z[j].flatten().tolist()))
                            items.append(dict(**view,j=j,answers=pack(data[n,rot]),target=pack(asked)))
        if done:
            for form in c.FORMS:
                for rot in range(2):
                    good,pool,mis,gru=[keep[form,rot,k,"ordinary"]["full"]for k in c.ARMS]
                    delta=keep[form,rot,"link","exchange"]["change"]
                    gates.append(dict(seed=i,form=form,reversed=rot,link=good,pool=pool,mispaired=mis,gru=gru,
                        exchange=delta,passed=int(repeated and good>=16 and good>=8+max(pool,mis)
                            and (form!="common" or delta>=12))))
    for name,rows in (("models",marks),("progress",steps),("totals",totals),("patterns",items),("gates",gates)):
        for j in range(0,len(rows),720):
            report.output("towline_%s_%02d.csv"%(name,j//720+1),rows[j:j+720])
    print("TOWLINE",len(marks),len(totals),len(items),len(gates))


if __name__=="__main__":emit()
