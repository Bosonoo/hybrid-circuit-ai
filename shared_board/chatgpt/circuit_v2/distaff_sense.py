"""DISTAFF. This isolated probe can only see the same current message as the author."""
from pathlib import Path
from collections import defaultdict
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import distaff_prepare as learn
from distaff_prepare import (read,save,where,studio,dc,restore,torch,guard,signs,identify,pin,
                             fingerprint,cases,ITEMS,sha)
import report
from loom_counts import buckets,rows

CUED=cases.test.PANELS
TESTS=(*CUED,"stem","cancel","ordinary")


def suite(i):
    cases0=cases.test.deck(i)
    groups={p:[]for p in TESTS}
    for j in range(0,48,4):
        current=cases0[j]
        assert all(r[2:]==current[2:]for r in cases0[j:j+4])
        _,roles,text,forms,cancel,other=current
        obj=ITEMS.index(roles[0][0])
        for p in CUED:
            groups[p].extend((q,obj*3+k)for k,q in enumerate(forms[p]))
        groups["stem"].append((text,-1))
        groups["cancel"].append((cancel,-1))
    for part in cases.prior.test(i).values():
        groups["ordinary"].extend((text,-1)for task,text,target in part)
    assert tuple(map(len,groups.values()))==(36,36,36,12,12,240)
    for p in CUED:assert sorted(q[1]for q in groups[p])==list(range(36))
    return groups


def stamp(doc,i):
    return dict(seed=i,fit=pin(doc),deck=pin(suite(i)),code=sha(Path(__file__)))


@torch.no_grad()
def exam(home,i,phase):
    t=time.monotonic()
    d=where(home,i)
    again=phase=="repeat"
    assert phase in ("exam","repeat")
    guard(home)
    actor=studio.load_model(home,i,"mixed")
    surface=actor.surface
    del actor
    source,doc=restore(home,i,surface)
    key=stamp(doc,i)
    loc=d/(phase+".json")
    if loc.exists():
        old=read(loc)
        assert old["proof"]["identity"]==key and old["hash"]==pin(old["proof"])
        if again:assert old["proof"]==read(d/"exam.json")["proof"]
        return
    cases0=suite(i)
    target=signs()
    model=fingerprint(source.state_dict())
    out={}
    for p in (TESTS[::-1]if again else TESTS):
        data=cases0[p]
        log=[]
        ix=range(0,len(data),12)
        for j in (reversed(ix)if again else ix):
            # Examiner labels are consumed only after the ordinary response signal.
            text=[s for s,k in data[j:j+12]]
            state,logit=source(*dc.features(surface.lines(text)))
            assert torch.isfinite(state).all()and torch.isfinite(logit).all()
            comp=identify(state,target)
            levels=logit.sigmoid().flatten()
            for b,(v,h) in enumerate(zip(comp,levels,strict=True)):
                idx=j+b
                val,pos=v.topk(2)
                answer=int(pos[0])if val[0]-val[1]>1.e-6 else -1
                expected=data[idx][1]
                log.append(dict(panel=p,j=idx,want=expected,head=answer,
                           active=int(h>=.5),strength=round(float(h)*1.e6),
                           gap=round(float(val[0]-val[1])*1.e6),signal=fingerprint(state[b]),
                           prompt=pin(data[idx][0])))
        out[p]=sorted(log,key=lambda r:r["j"])
    assert model==fingerprint(source.state_dict())
    proof=dict(identity=key,model=model,trials=out)
    assert time.monotonic()-t<3600
    if again:assert read(d/"exam.json")["proof"]==proof
    save(loc,dict(proof=proof,hash=pin(proof),seconds=time.monotonic()-t))
    print("DISTAFF sense",i,phase,pin(proof)[:16],flush=True)


def recount(data):
    result=defaultdict(list)
    cases1=buckets(data["contacts"],"seed","panel")
    assert set(cases1)=={(r["seed"],p)for r in data["preparation"]for p in TESTS}
    for row in data["preparation"]:
        i=row["seed"]
        d=suite(i)
        assert row["n"]==1280 and row["replay"]==10 and row["deck"]==pin(d)
        info={}
        for p in TESTS:
            items=cases1[i,p]
            tot=len(items)
            assert tot==len(d[p])
            for j,r in enumerate(items):
                assert r["j"]==j and (r["prompt"],r["want"])==(pin(d[p][j][0]),d[p][j][1])
                assert 0<=r["strength"]<=1000000 and r["active"]in (0,1)
                assert r["strength"]==500000 or int(r["strength"]>=500000)==r["active"]
            pred=[int(r["want"]>=0 and r["head"]==r["want"])for r in items]
            right=[v*r["active"]for v,r in zip(pred,items)]
            triple=sum(all(right[k:k+3])for k in range(0,tot,3))
            info[p]=dict(seed=i,panel=p,n=tot,distinct=len({r["prompt"]for r in items}),
                    active=sum(r["active"]for r in items),choice=sum(pred),selected=sum(right),triples=triple)
            result["sensitivity"].append(info[p])
        ok=info["quote"]["selected"]>=27 and max(info[v]["selected"]for v in CUED[1:])>=12
        passed=ok and info["stem"]["active"]<=3
        result["admission"].append(dict(seed=i,recognition=int(ok),quiet=int(info["stem"]["active"]<=3),
                                         sufficient=int(passed)))
    return result


def report_table(home):
    data=defaultdict(list)
    for i in (1,2,3):
        d=where(home,i)
        if not (d/"repeat.json").exists():continue
        pre,fit,one,two=[read(d/(q+".json"))for q in ("pre","fit","exam","repeat")]
        proof=one["proof"]
        assert proof==two["proof"]and one["hash"]==two["hash"]==pin(proof)and proof["identity"]==stamp(fit,i)
        assert fit["cfg"]==pre["cfg"]and fit["cfg"]["base"]==learn.register(i)
        assert fit["rows"][:110]==pre["rows"]
        pool,order=learn.sample(i,fit["cfg"]["base"]["seed"])
        assert fit["cfg"]["course"]==pin(pool)and fit["cfg"]["draw"]==pin(order)
        for obj,j in ((pre,100),(fit,1280)):
            z=learn.checkpoint(d,j,obj["cfg"],obj["mark"])
            assert z["log"]==pin(obj["rows"][:j])
            assert obj["rows"][j-1]["model"]==fingerprint(z["net"])
        assert fingerprint(z["net"])==proof["model"]
        data["preparation"].append(dict(seed=i,n=len(fit["rows"]),replay=fit["replay"],
                draw=pin(order),lessons=pin(pool),contacts=fit["cfg"]["contacts"],start=fit["cfg"]["first"],
                program=fit["cfg"]["base"]["code"],model=proof["model"],deck=pin(suite(i)),
                examiner=proof["identity"]["code"],receipt=one["hash"],again=sha(d/"repeat.json"),
                early=pre["mark"]["file"],final=fit["mark"]["file"],fit_ms=round(1000*fit["elapsed"]),
                pre_ms=round(1000*pre["elapsed"]),peak=max(fit["peak"],pre["peak"])))
        for r in fit["rows"]:
            if r["step"]%10 and r["step"]not in (1,101,110):continue
            x,y,w,b,v=r["loss"]
            data["learning"].append(dict(seed=i,step=r["step"],hit=r["hit"],released=r["released"],other=r["extra"],
                         cost=round(x,7),event=round(y,7),match=round(w,7),level=round(b,7),norm=round(v,7)))
        for p in TESTS:
            data["contacts"].extend(dict(seed=i,**r)for r in proof["trials"][p])
    assert data
    data.update(recount(data))
    for key,v in data.items():
        for j in range(0,len(v),480):
            report.output(f"distaff_{key}_{j//480+1:03d}.csv",v[j:j+480])
    verify()


def verify():
    data={k:list(rows(k,"distaff"))for k in ("preparation","contacts")}
    result=recount(data)
    for k,v in result.items():assert list(rows(k,"distaff"))==v
    print("DISTAFF",len(data["contacts"]),"purpose contacts",result["admission"])


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if sys.argv[1:]==["verify"]:verify()
    elif sys.argv[2]=="report":report_table(Path(sys.argv[1]))
    else:
        for n in sys.argv[3:]:exam(Path(sys.argv[1]),int(n),sys.argv[2])
