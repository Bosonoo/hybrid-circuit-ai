"""SWITCHPOINT. Replay a previous forced-station comparison. No training or device."""
from pathlib import Path
import sys,subprocess,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import carriage_run as cr

GROUPS={"first":range(4),"middle":range(4,8),"late":range(8,12),"layers":range(12),
        "other":range(12,15),"writing":[15],"all":range(16),"sham":[]}
PHASES=("station","question")
LEADS=("true","opposite")
FORMS=("known","novel")


def intervals(layout):
    q=[0]
    for group in layout:
        q.append(q[-1]+sum(group))
    assert len(q)==17 and q[-1]==28197
    return {name:[(q[j],q[j+1])for j in g]for name,g in GROUPS.items()}


def replace(x,y,cols):
    z=x.clone()
    for u,v in cols:z[:,u:v]=y[:,u:v]
    return z


def delta(x,y,cols):
    import torch
    def sub(z):return torch.cat([z[:,u:v]for u,v in cols],dim=-1).double()
    a,b=sub(x),sub(y)
    d=torch.linalg.vector_norm(a-b,dim=-1)
    n=.5*(torch.linalg.vector_norm(a,dim=-1)+torch.linalg.vector_norm(b,dim=-1))
    return list(zip(d.tolist(),(d/n.clamp_min(1e-12)).tolist(),strict=True))


def likelihood(clock,first,state,targets):
    """Score actual target pieces including the stop. No prefix affects any other trial."""
    import torch
    assert all(row and row[-1]==3 and 3 not in row[:-1] for row in targets)
    z=torch.zeros(len(targets),dtype=torch.float64)
    peaks=first.double().log_softmax(-1)
    for step in range(max(map(len,targets))):
        if step:
            chosen=[[row[step-1]] if step<len(row)else[3] for row in targets]
            pred,state=clock.advance(chosen,state.clone())
            peaks=pred.double().log_softmax(-1)
        for j,row in enumerate(targets):
            if step<len(row):z[j]+=peaks[j,row[step]]
    assert torch.isfinite(z).all() and (z<=0).all()
    return z.tolist()


def answer(clock,mask,alphabet,x,cues,rows,targets):
    from carriage_read import s,r,w,torch
    out,tail=s.answer(clock,mask,cues,x.clone())
    p,entry=clock.advance(cues,x.clone())
    assert r.freeze(entry)==out["start"] and r.freeze(tail)==out["end"]
    pred=list(s.decode(out,alphabet,mask,12))
    yes,no=[likelihood(clock,p,entry,t)for t in targets]
    scores=[]
    for name,row,plus,minus in zip(pred,rows,yes,no,strict=True):
        scores.append(dict(direct=int(s.exact(name,row["worker"])),
            rival=int(s.exact(name,row["other"])),words=len(name["ids"]),
            reply=w.stamp(name),right=plus,other=minus,gap=plus-minus))
    return out,p.double().softmax(-1),scores


def replay(clock,views,labels,rows,archive,mask,alphabet,ids,again):
    from carriage_read import r,w,torch
    idx=r.key(rows)
    v=views[idx]
    cand=tuple([[*ids(x[k]),3]for x in rows]for k in ("worker","other"))
    assert all(u!=v for u,v in zip(*cand,strict=True))
    assert all(bool(mask[x].all()) for part in cand for x in part)
    order=lambda v:list(reversed(v)) if again else list(v)
    record=archive["probe"][idx]
    head,st=r.inspect(clock,mask,v["first"])
    assert head==record["inspect"] and r.freeze(st)==record["start"]
    states={k:{}for k in PHASES}
    routes={};signature={}
    requests=v["request"]
    cuts=[[2]for _ in rows]
    assert all(q[0]==1 and q[-2:]==[3,2] for q in requests)
    for lead in order(LEADS):
        _,start=clock.advance(labels[idx][lead],st.clone())
        assert r.freeze(start)==record[lead]["start"]
        states["station"][lead]=start
        _,end=clock.advance([x[:-1]for x in requests],start.clone())
        states["question"][lead]=end
        routes[lead]=answer(clock,mask,alphabet,start,requests,rows,cand)
        assert routes[lead][0]==record[lead]["worker"]
        signature[lead]=[r.freeze(t[lead])for t in states.values()]
    cols=intervals(clock.layout)
    evidence={}
    for phase in order(PHASES):
        pairs=states[phase]
        u,b=(pairs[k]for k in LEADS)
        for group in order(GROUPS):
            key=phase+"_"+group
            evidence[key]=dict(change=delta(u,b,cols[group]) if group!="sham"else [[0.,0.]]*len(rows))
            for lead in order(LEADS):
                alt=LEADS[1-LEADS.index(lead)]
                z=replace(pairs[lead],pairs[alt],cols[group])
                cue=requests if phase=="station"else cuts
                tape,prob,entries=answer(clock,mask,alphabet,z,cue,rows,cand)
                if group in ("all","sham"):
                    control=routes[alt if group=="all" else lead]
                    assert control[0]==tape and torch.equal(control[1],prob) and control[2]==entries
                for el,tv in zip(entries,(prob-routes[lead][1]).abs().sum(-1).mul(.5).tolist(),strict=True):
                    el["tv"]=tv
                evidence[key][lead]=entries
    assert signature=={lead:[r.freeze(t[lead])for t in states.values()]for lead in LEADS}
    return dict(snapshots=signature,comparison=evidence)


def source_code():
    from carriage_read import scripts,w
    return {**scripts(),"switchpoint":w.digest(Path(__file__))}


def child(src,out,i,a,phase):
    import carriage_read as c
    from carriage_read import r,w,torch
    assert phase in ("exam","repeat")
    again=phase=="repeat"
    started=time.monotonic()
    c.guard(out)
    d=cr.location(out,i,a)
    q=w.read(d/"exam.json")["proof"]
    assert q==w.read(d/"repeat.json")["proof"]and q["programs"]==c.scripts()
    net,ref=c.identify(src,out,i,a,d)
    assert ref==q["ref"]
    dest=out/f"v2switchpointcheck{i}"/a
    assert dest.resolve()==dest and dest.is_relative_to(out)
    dest.mkdir(exist_ok=True,parents=True)
    f=dest/(phase+".json")
    home=c.split(src,out)
    tok,mask,letters,views,labels=c.make_views(home,i)
    ids=c.blue.b.encoder(home)
    assert w.stamp(labels)==q["label"] and w.stamp(mask.tolist())==q["masks"]
    findings={}
    with torch.no_grad():
        clock=c.Clock(net,"cuda")
        assert clock.proof==q["layout"]
        for arm in r.ordered(FORMS,again):
            assert w.stamp(views[arm])==q["groups"][arm]["views"]
            archive=d/(arm+".json")
            assert w.digest(archive)==q["groups"][arm]["library"]
            bag=w.read(archive)
            groups=c.c.balanced() if arm=="known" else c.rb.full()
            result={}
            for rows in r.ordered(groups,again):
                if rows[0]["part"]!=2:continue
                result[r.key(rows)]=replay(clock,views[arm],labels,rows,bag,mask,tok,ids,again)
                c.guard(out)
                assert time.monotonic()-started<1800
            assert set(result)=={"200","201","210","211"}
            findings[arm]=result
    assert w.flat(net)==ref["whole"]
    evidence=dict(ref=ref,parent=w.stamp(q),observed=findings,layout=clock.layout,
                  code=source_code(),clock=clock.proof,ticks=clock.ticks)
    import json
    evidence=json.loads(json.dumps(evidence,allow_nan=False))
    previous=out/f"v2switchpoint{i}"/a/"exam.json"
    if previous.is_file():
        assert i==2 and a=="before"
        assert w.digest(previous)=="4df783cd6b588c531a2b9d958fde0aa04cbf998b0add1fe620486a2a5f97d006"
        x=w.read(previous)["proof"]
        assert dict(x,code=evidence["code"])==evidence
    if again:assert evidence==w.read(dest/"exam.json")["proof"]
    if f.exists():assert w.read(f)["proof"]==evidence
    else:c.s.note(f,dict(proof=evidence,seconds=time.monotonic()-started))
    print("SWITCHPOINT",i,a,phase,clock.ticks,round(time.monotonic()-started,2),w.stamp(evidence),flush=True)


def run(src,out,i,a):
    from study_yielding import Cooperative
    cr.cache.split(src,out)
    assert a in ("before","after") and i in (1,2,3)
    assert (cr.location(out,i,a)/"repeat.json").is_file()
    data=b""
    if a=="after":
        f,pin=cr.cache.pin(out,"homeroom",i,"review")
        with Cooperative(f)as file:data=file.read()
        cr.cache.verify(data,pin)
    for phase in ("exam","repeat"):
        subprocess.run([sys.executable,"-I","-B",str(Path(__file__).resolve()),str(src),str(out),
            str(i),a,phase],check=True,input=data,timeout=2400)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    sr,vol=map(Path,sys.argv[1:3])
    assert sr==sr.resolve() and vol==vol.resolve()and sr!=vol
    if len(sys.argv)==5:run(sr,vol,int(sys.argv[3]),sys.argv[4])
    else:
        assert len(sys.argv)==6
        child(sr,vol,int(sys.argv[3]),sys.argv[4],sys.argv[5])
