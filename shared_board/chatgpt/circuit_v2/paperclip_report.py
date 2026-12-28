"""PAPERCLIP. Keep the private story records local and export hashes and disaggregated outcomes."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import paperclip_run as run
from paperclip_run import code,folder,s,sha,read,verify,fingerprint,torch
from paperclip_measure import contact,score,PANELS,CUTS,LANG,tasks,original,pin,syllabus
from report import output
import paperclip_counts as public


def check(h,i):
    d=folder(h,i)
    x=read(d/"contact.json")
    z=x["proof"]
    cfg=z["identity"]
    assert cfg["code"]==code()and cfg["seed"]==i and cfg["cases"]==syllabus(i)==run.SEAL
    assert x["stamp"]==pin(z)
    ref=read(s.folder(h,i)/"check.json")
    assert ref["model"]==cfg["model"]and ref["package"]==cfg["pack"]
    actor,_,_,_=s.load(h,i)
    with s.model.routed(actor.author.net,"slow"):
        assert run.collect(actor,i)==z["probe"]
    assert fingerprint(actor.author.net.state_dict())==cfg["model"]
    return cfg,z["probe"],actor.author.lex


def items(h,i,d,lex,info,probe,arm,p,j,task):
    a,b=[d/f"{phase}_{arm}_{p}_{j}.json"for phase in ("exam","repeat")]
    x,y=read(a),read(b)
    r=x["proof"]
    assert r==y["proof"]and pin(r)==x["stamp"]==y["stamp"]
    assert r["identity"]==info and r["task"]==pin(task)and (r["arm"],r["panel"],r["index"])==(arm,p,j)
    original_case=original(p,j)
    control=()
    if arm=="present"and original_case:
        panel,u=original_case
        exam=s.folder(h,i)/f"{panel}_exam{u}.json"
        repeat=s.folder(h,i)/f"{panel}_repeat{u}.json"
        prev,later=read(exam),read(repeat)
        v=prev["proof"]
        assert v==later["proof"]and prev["digest"]==later["digest"]==pin(v)
        assert v["identity"]["package"]==info["pack"]and v["task"]==pin(task)
        control=v["control"]
        assert len(control)==len(r["turns"])
    data=[]
    tag=dict(seed=i,arm=arm,panel=p,j=j)
    for k,(line,observed,meta)in enumerate(zip(task["turns"],r["turns"],probe,strict=True)):
        record=observed["record"]
        verify(record,meta)
        if control:
            baseline=control[k]
            assert baseline["state"]==observed["state"]and baseline["stamp"]==pin(record)
        fields=contact(p,task,k,meta,lex)
        verdict=score(p,task,k,fields,record,lex)
        data.append(dict(**tag,k=k,name=line[0],cue=pin(line[1]),record=pin(record),
                         state=observed["state"],**verdict))
    time=dict(**tag,first=sha(a),repeat=sha(b),proof=pin(r),task=r["task"],items=pin(data),
              ms=round(1000*x["seconds"]),again=round(1000*y["seconds"]),control=int(bool(control)))
    return time,data


def collect(h,i):
    d=folder(h,i)
    cfg,probe,lex=check(h,i)
    sites=[];times=[];out=[]
    for cut in CUTS:
        for p in PANELS:
            for j,(z,t)in enumerate(zip(probe[cut][p],tasks(i,p),strict=True)):
                for k,(r,v)in enumerate(zip(z,t["turns"],strict=True)):
                    meta=contact(p,t,k,r,lex)
                    sites.append(dict(seed=i,cut=cut,panel=p,j=j,k=k,cue=pin(v[1]),**meta))
    for arm in LANG:
        src=probe["native"if arm in ("native","joint")else "present"]
        for p in PANELS:
            for j,t in enumerate(tasks(i,p)):
                tm,details=items(h,i,d,lex,cfg,src[p][j],arm,p,j,t)
                times.append(tm)
                out.extend(details)
    row=dict(seed=i,pack=cfg["pack"],model=cfg["model"],n=cfg["count"],schedule=cfg["cases"],
             scripts=pin(cfg["code"]),contact=sha(d/"contact.json"),sites=pin(sites),
             times=pin(times),replies=pin(out))
    return [row],sites,times,out


def report(h):
    table={k:[]for k in public.RAW}
    models={r["seed"]for r in public.rows("models","streetcar")}
    for i in (1,2,3):
        d=folder(h,i)
        if i not in models or not all((d/f"{phase}_{a}_{p}_{j}.json").exists()
            for a in LANG for p in PANELS for j in range(len(tasks(i,p)))for phase in ("exam","repeat")):continue
        for k,v in zip(public.RAW,collect(h,i),strict=True):table[k].extend(v)
    table.update(public.total(**table))
    for k,v in table.items():
        for j in range(0,len(v),384):output(f"paperclip_{k}_{j//384+1:03d}.csv",v[j:j+384])
    public.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with torch.no_grad():report(Path(sys.argv[1]))
