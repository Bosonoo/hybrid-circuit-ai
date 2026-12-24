"""DOGEAR. Simulator attacks the page, never writes a reply or steers the hand."""
from pathlib import Path
from time import monotonic
import sys,os
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import dogear_cell as actor
import dogear_turn as lab
import dogear_fit as fit
import pageseal_run as pre
from pageseal_run import hp,w,room,original,cases

BRANCHES=("normal","latest","blocked","substitute")


def scripts():
    return {**pre.scripts(),**fit.scripts(),"dogear_run":w.digest(Path(__file__)),
            "dogear_turn":w.digest(Path(lab.__file__))}


def keep(file,track,p,atlas,again):
    arr=lab.store(track,p)
    sig=original.stamp(arr)
    if file is not None:
        if not again and not file.exists():
            with file.open("xb") as out:np.savez(out,**arr)
        with np.load(file,allow_pickle=False) as z: arr=dict(z)
    assert original.stamp(arr)==sig
    t,q=lab.recover(arr,atlas)
    assert t.person.core.elapsed==q.time==p.time and np.array_equal(p.frame(),q.frame())
    return arr,sig


def trial(net,atlas,face,arm,chapter,k,rev,out,fixture):
    plan,tag,old,_=chapter[k]
    saved=old["save"]
    assert old["case"]==k
    result=dict(index=k,source=w.digest(arm/(tag+".json")),turns={},states={},other=-1)
    if "story" not in saved:return result
    initial,desk=pre.load(arm,tag,saved["story"],atlas,"story")
    entry=actor.start(net,initial)
    assert not np.any(entry.prior) and not np.any(entry.live)
    net.dog_control="normal"
    ask,_,question=cases.requests(old["form"],k,plan)
    cfg,check=hp.page(atlas,face,plan,3)
    assert check==question
    greet=plan["posts"][1][0]
    def freeze(key,t,p):
        path=out/(tag+"_"+key+".npz") if key!="story" and not fixture else None
        bundle,stamp=keep(path,t,p,atlas,rev)
        result["states"][key]=dict(state=stamp,file=w.digest(path) if path else "")
        return bundle
    first=freeze("story",entry,desk)
    def turn(key,src,msg):
        net.dog_control="latest" if key=="latest" else "off" if key=="off" else "normal"
        t,p=lab.recover(src,atlas)
        t,p=lab.between(net,t,p,atlas,cfg,msg,buttons=key!="blocked")
        if key=="substitute" and len(p.books)>1:
            alt=pre.donor(chapter,k)
            if alt>=0:
                actual=chapter[alt][2]["visits"][2]
                changed=actual["sent"]
                if actual["submitted"] and changed and changed!=p.books[1]:
                    oldtrace=pre.older.trace(p.books[1])
                    if not torch.equal(oldtrace,pre.older.trace(changed)):
                        altpages=p.books.copy()
                        altpages[1]=changed
                        p.show(altpages)
                        result["other"]=alt
        if fixture:
            view=lab.panel(atlas,p)
            rgb=p.frame()
            # Same boundary state and pixels. Different unobserved examiner book.
            boot=lab.store(t,p)
            a,b,_,_=actor.tick(net,rgb,t,view)
            first_state=original.stamp(lab.store(b,p))
            t,p=lab.recover(boot,atlas)
            story=p.books
            p.books=["not presented"]
            c,d,_,_=actor.tick(net,rgb,t,view)
            p.books=story
            assert np.array_equal(a,c) and original.stamp(lab.store(d,p))==first_state
            t,p=lab.recover(boot,atlas)
        t,p,row=lab.runturn(net,t,p,atlas,reverse=rev)
        result["turns"][key]=row
        return t,p
    if not rev:turn("now",first,question)
    t,p=turn("hello",first,greet)
    if hp.ready(t.person,p):
        middle=freeze("middle",t,p)
        t,p=turn("draw",middle,ask)
        if hp.ready(t.person,p):
            later=freeze("later",t,p)
            for key in (reversed(BRANCHES) if rev else BRANCHES):
                turn(key,later,question)
    if rev:turn("now",first,question)
    return result


def run(h,i,kind,phase):
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    assert sys.flags.isolated and not sys.flags.optimize
    assert phase in ("check","exam","replay") and i in (1,2,3)
    t0=monotonic()
    room(h)
    out=fit.root(h,i)/kind
    fixture=phase=="check"
    if not fixture:out.mkdir(exist_ok=True)
    arm=hp.site(h,i)/"off"
    v=w.read(arm/"exam.json")["proof"]
    assert v==w.read(arm/"replay.json")["proof"] and v["scripts"]==hp.scripts()
    net,_,receipt=hp.system.retrieve(h,i,"off")
    face=receipt["earlier"]["face"]
    atlas,seal=hp.desk.surface.atlas(h)
    assert v["atlas"]==seal and v["policy"]==receipt["policy"] and v["arm"]=="off" and v["seed"]==i
    wires=fit.attach(h,i,kind,net)
    proof=dict(seed=i,policy=v["policy"],scripts=scripts(),exam=w.digest(arm/"exam.json"),
               replay=w.digest(arm/"replay.json"),fit=wires,extra=net.dog.width+33,kind=kind,cases={},steps=0)
    rev=phase=="replay"
    for form in (reversed(cases.PANELS) if rev else cases.PANELS):
        chapter=pre.prepare(arm,v,atlas,form)
        for k in (reversed(chapter) if rev else chapter):
            if fixture and k!=2:continue
            room(h)
            tag=chapter[k][1]
            row=trial(net,atlas,face,arm,chapter,k,rev,out,fixture)
            if fixture:
                assert row==trial(net,atlas,face,arm,chapter,k,True,out,fixture)
                print("DOGEAR check",i,kind,sorted(row["turns"]),round(monotonic()-t0,1),flush=True)
                return
            proof["cases"][tag]=hp.signed(out,tag,row,rev)
            proof["steps"]+=sum(r["elapsed"] for r in row["turns"].values())
            print("DOGEAR",i,kind,phase,tag,proof["steps"],round(monotonic()-t0,1),flush=True)
    if rev:assert proof==w.read(out/"exam.json")["proof"]
    dest=out/(phase+".json")
    if dest.exists():assert w.read(dest)["proof"]==proof
    else:w.write(dest,dict(proof=proof,seconds=monotonic()-t0))


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.no_grad():run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3],sys.argv[4])
