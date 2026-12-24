"""SHIPYARD. Earlier complete visits plus blind branches after the actual illustration."""
from pathlib import Path
from time import monotonic
import sys,os
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import shipmate_run as opening
from shipmate_run import port as system,lab,actor,hp
from homeport_port import live,cases,Desk,w,original,ready,page,room,desk
from storymark_run import signed

PHASES=("exam","replay")
PROBES=("delayed","hold","cancel","closed")
READERS=dict(pair="revision_pair",reference="reference",ordered="original_ordered",gru="revision_gru",
             returning="revision_pair")


def site(h,i):return h/f"v2shipyard{i}"


def scripts():
    return {**opening.scripts(),"shipyard_run":w.digest(Path(__file__))}


def snap(t,p,path,atlas,again):
    arr=lab.store(t,p)
    digest=original.stamp(arr)
    if not again and not path.exists():
        with path.open("xb")as stream:np.savez(stream,**arr)
    with np.load(path,allow_pickle=False)as x:loaded=dict(x)
    assert digest==original.stamp(loaded)
    z,r=lab.recover(loaded,atlas)
    assert np.array_equal(r.frame(),p.frame())
    assert t.person.core.elapsed==p.time==r.time and r.books==p.books
    return loaded,dict(state=digest,file=w.digest(path))


def case(net,pair,atlas,face,task,form,k,root,again):
    entry=live.initial(net,pair)
    t=actor.start(net,entry)
    p=Desk(atlas,*page(atlas,face,task,0))
    label=form+"_%02d"%k
    ask,hold,query=cases.requests(form,k,task)
    greet=task["posts"][1][0]
    data=dict(case=k,form=form,layout=w.stamp(task),requests=w.stamp([ask,hold,query]),
              visits=[],probes={},save={},ready=0,comparisons={},controls={})
    for j in range(3):
        if j:
            if not ready(t.person,p):break
            t,p=lab.between(net,t,p,atlas,*page(atlas,face,task,j))
        t,p,post=lab.runturn(net,t,p,atlas,reverse=again)
        data["visits"].append(post)
    data["length"]=p.time
    if len(data["visits"])<3 or not ready(t.person,p):return data
    cfg,question=page(atlas,face,task,3)
    assert query==question
    source,data["save"]["story"]=snap(t,p,root/(label+"_story.npz"),atlas,again)
    def trial(start,question,buttons=True,stop=False):
        history,ui=lab.recover(start,atlas)
        history,ui=lab.between(net,history,ui,atlas,cfg,question,buttons)
        return lab.runturn(net,history,ui,atlas,cancel=stop,reverse=again)
    if not again:data["probes"]["name"]=trial(source,query)[2]
    t,p,log=trial(source,greet)
    data["visits"].append(log)
    if ready(t.person,p):
        data["ready"]=1
        pause,data["save"]["pause"]=snap(t,p,root/(label+"_pause.npz"),atlas,again)
        for branch in reversed(PROBES)if again else PROBES:
            t,p,row=trial(pause,hold if branch=="hold"else ask,branch!="closed",branch=="cancel")
            data["probes"][branch]=row
            if branch=="delayed"and ready(t.person,p):
                art,data["save"]["art"]=snap(t,p,root/(label+"_art.npz"),atlas,again)
                # Always reload the saved art, never the result of another answer.
                # Include the same natural decision when reordering the controls.
                sequence=("return","bypass","hidden")
                for test in reversed(sequence)if again else sequence:
                    net.dog_control="off"if test=="bypass"else"normal"
                    assert original.stamp(art)==data["save"]["art"]["state"]
                    _,_,reply=trial(art,query,buttons=test!="hidden")
                    if test=="return":data["probes"][test]=reply
                    else:data["comparisons"][test]=reply
                net.dog_control="normal"
                assert data["probes"]["return"]["full"]==data["comparisons"]["bypass"]["full"]
    if again:data["probes"]["name"]=trial(source,query)[2]
    return data


def run(h,i,a,phase):
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()and sys.flags.isolated and not sys.flags.optimize
    room(h)
    assert i in (1,2,3)and a in READERS and phase in (*PHASES,"check")
    t0=monotonic()
    root=site(h,i)/a
    root.mkdir(parents=True,exist_ok=True)
    mode="normal"if a=="returning"else"off"
    arm=READERS[a]
    net,pair,receipt=system.load(h,i,arm,mode)
    face=receipt["source"]["earlier"]["face"]
    atlas,seal=desk.surface.atlas(h)
    q=system.site(h,i)/arm/"port.json"
    old=hp.site(h,i)/mode
    base=w.read(old/"exam.json")["proof"]
    assert base==w.read(old/"replay.json")["proof"]and base["scripts"]==hp.scripts()
    assert base["policy"]==receipt["source"]["policy"]and seal==base["atlas"]
    cues=system.earlier.site(h,i)/"replay.json"
    assert w.digest(cues)==receipt["portvoice"]
    posted=w.read(cues)["proof"]
    proof=dict(seed=i,arm=a,policy=receipt["policy"],port=w.digest(q),atlas=seal,
               scripts=scripts(),interval=lab.world.GAP,cases={},ticks=0,
               limits=[lab.LIMIT,lab.BROWSE,lab.INK,lab.SETTLE],reader=arm,style=mode,prior=w.digest(old/"replay.json"),cue=w.digest(cues))
    again=phase=="replay"
    order=[(f,k,p)for f in cases.PANELS for k,p in enumerate(cases.cases(f))]
    for form,k,task in (reversed(order)if again else order):
        room(h)
        key=form+"_%02d"%k
        if phase=="check":
            # No scoring. Keep the same numerical travel and seal tests
            # in an isolated temporary private directory.
            import tempfile
            with tempfile.TemporaryDirectory(dir=site(h,i))as scratch:
                record=case(net,pair,atlas,face,task,form,k,Path(scratch),False)
                count=len(record["visits"])+len(record["probes"])
                assert record==case(net,pair,atlas,face,task,form,k,Path(scratch),True)
                print("SHIPYARD rehearsal",i,a,count,round(monotonic()-t0,2),flush=True)
            return
        val=case(net,pair,atlas,face,task,form,k,root,again)
        first=val["visits"][0]
        assert first["decision"]==posted["examples"][key]["0"]["volts"][arm]
        assert w.digest(old/(key+".json"))==base["cases"][key]
        parent=w.read(old/(key+".json"))
        assert first["before"]==parent["visits"][0]["before"]
        assert val["layout"]==parent["layout"] and val["requests"]==parent["requests"]
        val["previous"]=base["cases"][key]
        proof["cases"][key]=signed(root,key,val,again)
        n=sum(x["elapsed"]for x in val["visits"]+list(val["probes"].values())+list(val["comparisons"].values()))
        proof["ticks"]+=n
        print("SHIPYARD",i,a,phase,key,len(val["visits"]),n,round(monotonic()-t0,2),flush=True)
    file=root/(phase+".json")
    if again:assert proof==w.read(root/"exam.json")["proof"]
    if file.exists():assert w.read(file)["proof"]==proof
    else:w.write(file,dict(proof=proof,seconds=monotonic()-t0))


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.no_grad():run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),*sys.argv[3:])
