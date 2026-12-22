"""FRONTISPIECE. Fork the true end state and grade unaided words and specificity."""
from pathlib import Path
import time
import sys
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import limelight_fit as lab
import frontispiece_cell as body
import frontispiece_cases as task
import verso_run as archive
from verso_run import source,read,store,signature,digest,PARENTS,N,Return

CODE=tuple(dict.fromkeys(("frontispiece_run","frontispiece_cases","frontispiece_cell",
   "backdrop_scores","inkstop_cell","limelight_cell","limelight_fit","turnpage_cell",
   "inset_body","marginaliar_release","verso_run","midstream_cases",*source.FILES)))


def folder(h,a,i):
    return h/("v2frontispiece"+a+str(i))


def config(h,a,i,get=read):
    p=lab.folder(h,a,i)
    o=source.folder(h,a,i,"open")
    assert get(p/"settings.json")==lab.config(h,a,i,get)
    assert get(p/"restart.json")==lab.proof(p,get(p/"result.json"))
    assert get(o/"settings.json")==source.design(h,a,i,"open",get)
    assert get(o/"restart.json")==source.proof(o)
    q=source.access.folder(h,a,i)
    assert get(q/"restart.json")==source.access.proof(q,get(q/"result.json"))
    return dict(actor=a,seed=i,protocol=task.seal(),page=digest(p/"restart.json"),
           reader=digest(o/"restart.json"),signal=digest(q/"fit.json"),
           codes={k:digest(Path(__file__).with_name(k+".py")) for k in CODE},
           torch=str(torch.__version__),numpy=str(np.__version__),limit=12)


def models(h,a,i):
    root=lab.folder(h,a,i)
    writer,light,tiles=lab.previous.world(h,a,i,"open")
    allm={}
    for mode in task.MODES:
        field=Return(lab.restore(h,a,i,read(root/"settings.json"),mode))
        deposit=field.deposit
        def update(x,pieces,old=deposit,route=mode):
            return old(lab.wire.surface(x,route),pieces)
        field.deposit=update
        allm[mode]=source.base.Select(writer.reader,writer.port,writer.pins,field,writer.polarity)
    coeff=read(source.access.folder(h,a,i)/"fit.json")["weights"]["early"]
    assert len(coeff)==16
    return allm,light,tiles,coeff


def present(w,stage,screen,view,decision):
    calls=[]
    def expose(j):
        calls.append(j)
        return screen.read(view,j)
    out,live,reading,eye,sight=body.respond(w,stage,decision,expose)
    assert calls==list(np.flatnonzero(decision))
    return out,live,reading,eye,sight


def run_fork(h,a,i,world,v,d):
    modes,light,tiles,coeff=world
    old,z,docs,pages,_=archive.sources(h,a,i,"open",v,d)
    auth=modes["timely"]
    early=source.traces(auth,source.relay.rc.alphabet(),docs)
    assert pages==[y[2] for y in early]
    screen=source.Display(light,tiles,d,pages)
    zero=np.zeros(N,dtype=bool)
    yes=np.ones(N,dtype=bool)
    initial=source.src.key(z)
    assert initial==old["name"]["initial"]
    runs={}
    for k in task.FIELDS:
        questions=task.questions(k)
        stage,level,similar,preview,effort=body.consider(auth,z[1],questions,early[d][0],coeff)
        after=source.fingerprint(stage[1])
        selected=level>0.
        mark=[]
        for j in range(N):
            mark.append(dict(question=signature(questions[j]),look=int(selected[j]),
                     alignment=float(similar[j]),drive=float(level[j]),effort=effort[j],
                     prepared=signature(preview[j])))
        arms={}
        # Generate actual decisions first. The other arms cannot retroactively
        # change a choice or a stored draft. Each question begins at z.
        for mode,w in modes.items():
            blocks={}
            for key in (task.PATHS if mode=="timely" else task.SHORT):
                view=key if key in ("blank","other") else "own"
                take=selected if key=="chosen" else zero if key=="denied" else yes
                out,live,r,eye,sight=present(w,stage,screen,view,take)
                assert initial==source.src.key(z) and after==source.fingerprint(stage[1])
                blocks[key]=(out,source.fingerprint(live),r,eye,sight)
            arms[mode]=blocks
        core=arms["timely"]
        assert core["blank"][0]==core["denied"][0]
        for blocks in arms.values():
            for j,on in enumerate(selected):
                expect=(blocks["own"] if on else core["denied"])[0][j]
                assert blocks["chosen"][0][j]==expect
        runs[k]=(mark,after,arms)
    # Ground truth exists only on the examiner side after every reply.
    values=task.targets(v,docs)
    return grade(a,i,v,d,pages,runs,modes,values,initial,screen)


def grade(a,i,v,d,pages,runs,modes,values,initial,screen):
    cases=[]
    outcomes=[]
    for k,(mark,after,arms) in runs.items():
        for mode,w in modes.items():
            for key,block in arms[mode].items():
                answers,live,reading,eye,sight=block
                voltages=w.field.currents(reading)[0]
                for j in range(N):
                    original=values[d][j]
                    x,y=original[k],values[1-d][j][k]
                    granted=int(key not in ("denied","chosen") or (key=="chosen" and mark[j]["look"]))
                    view=key if key in ("blank","other") else "own"
                    rival=view=="other"
                    wanted=y if rival else x
                    page=pages[1-d if rival else d][j]
                    where=lab.previous.task.examine(reading,page,sight[j],j,wanted,original["name"],
                                            w.pins,eye,voltages)
                    image=screen.info[view,j]["exact"] if granted else 0
                    outcomes.append(dict(actor=a,seed=i,panel=v,draw=d,j=j,task=k,mode=mode,
                          path=key,opened=granted,eligible=int(bool(x)),source=int(bool(wanted)),
                          seen=image,**task.mark(answers[j],x,y,original["name"]),
                          fits=where["stopped"],stored=where["slots"],peak=where["strongest"],
                          internal=where["spelling"],control=where["reader_on"],slot=where["location"],
                          mass=where["weight"],release=float(reading.release[j]),
                          activity=live,prior=initial,heard=after))
        tiles={(x["j"],x["mode"],x["path"]):x for x in outcomes if x["task"]==k}
        for j in range(N):
            def row(path,mode="timely"):
                return tiles[j,mode,path]
            def get(path,mode="timely"):
                return row(path,mode)["ok"]
            own=row("own")
            take=row("chosen")
            s=take["ok"]
            fresh=get("denied")
            other=row("other")["alt"]
            x,y=values[d][j][k],values[1-d][j][k]
            repaired=s*(1-fresh)
            cases.append(dict(actor=a,seed=i,panel=v,draw=d,j=j,task=k,**mark[j],
                eligible=int(bool(x)),different=int(bool(x and y and x!=y)),
                direct=fresh,granted=own["ok"],selected=s,blank=get("blank"),partner=other,
                repaired=repaired,spoiled=fresh*(1-s),strong=repaired*other*(1-get("blank")),
                raw=own["internal"],trial=take["internal"],available=own["fits"],
                strongest=own["peak"],fresh=take["seen"],lost_forced=s*(1-own["ok"]),
                extra_forced=own["ok"]*(1-s),local=get("chosen","local"),
                prior=get("chosen","prior"),given_local=get("own","local"),given_prior=get("own","prior")))
    assert len(cases)==N*4 and len(outcomes)==len(cases)*9
    return dict(cases=cases,outcomes=outcomes)


def inputs(p,cfg,v,d):
    return dict(config=signature(cfg),panel=v,draw=d,source=digest(p/"settings.json"))


def finish(cfg,packets):
    rows=sum([b["cases"] for b in packets],[])
    return dict(settings=signature(cfg),blocks=signature(packets),**task.aggregate(rows))


def proof(p,result):
    return dict(registered=digest(p/"settings.json"),result=digest(p/"result.json"),
                replay=result["blocks"],n=192)


@torch.inference_mode()
def run(h,a,i,k,restart):
    assert k=="open"
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    tick=time.monotonic()
    cfg=config(h,a,i)
    p=folder(h,a,i)
    p.mkdir(exist_ok=True)
    lab.put(p/"settings.json",cfg,restart)
    world=models(h,a,i)
    packets=[]
    for v in task.PANELS:
        for d in (0,1):
            f=p/(v+str(d)+".json")
            meta=inputs(p,cfg,v,d)
            if restart or not f.is_file():
                block=run_fork(h,a,i,world,v,d)
                packet=dict(**meta,**block)
                lab.put(f,packet,restart)
            packet=read(f)
            assert all(packet[x]==y for x,y in meta.items())
            packets.append(packet)
            print(a,i,v,d,round(time.monotonic()-tick,1),flush=True)
    result=finish(cfg,packets)
    lab.put(p/"result.json",result,restart)
    if restart:
        lab.put(p/"restart.json",proof(p,result),False)
    print("verified",restart,result["met"])


if __name__=="__main__":
    run(**lab.previous.args())
