"""DOGEARX. Audit actual page replacement, add only previously missing interventions."""
from pathlib import Path
import os,sys,json
from time import monotonic
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import numpy as np
import dogear_run as old
from dogear_run import lab,hp,fit,pre,w,cases,original,room


def site(h,i,a):return h/f"v2dogearx{i}"/a


def scripts():
    return {**old.scripts(),"dogearx_run":w.digest(Path(__file__))}


def mark(r):
    return dict(tested=r["tested"],took=r["took"],agreed=r["agreed"],changed=r["changed"],
        moved=int(len(r["flips"])==1 and r["flips"][0][1]==53),
        opened=r["ink"]["opened"],marks=r["ink"]["marks"],attempts=r["attempts"],
        applied=r["applied"],held=r["held"],fields=r["fields"],blocked=r["blocked"],
        missing=r["missing"],doubled=r["doubled"],duration=r["elapsed"],mode=r["mode"],
        actions=r["actions"],full=r["full"],result=r["result"],receipt=w.stamp(r))


def trial(net,atlas,face,path,chapter,k,rev,src,fixture):
    plan,tag,prior,_=chapter[k]
    r=w.read(path/(tag+".json"))
    assert r["index"]==k and src["cases"][tag]==w.digest(path/(tag+".json"))
    assert r["source"]==w.digest(hp.site(path.parents[1],src["seed"])/"off"/(tag+".json"))
    for n,d in r["states"].items():
        if n!="story":assert d["file"]==w.digest(path/(tag+"_"+n+".npz"))
    normal=r["turns"]["normal"]
    sub=r["turns"]["substitute"]
    out=dict(other=r["other"],added=-1,normal=mark(normal),old=mark(sub),twin="",
       extra={},case_file=src["cases"][tag],prior=r["states"]["later"]["state"],
       file=r["states"]["later"]["file"],screen="",original="",replacement="")
    with np.load(path/(tag+"_later.npz"),allow_pickle=False)as q:arr=dict(q)
    assert original.stamp(arr)==out["prior"]
    cfg,msg=hp.page(atlas,face,plan,3)
    assert msg==cases.requests(prior["form"],k,plan)[2]
    def openview():
        t,p=lab.recover(arr,atlas)
        assert hp.ready(t.person,p)
        return lab.between(net,t,p,atlas,cfg,msg,buttons=True)
    _,p=openview()
    out["screen"]=original.stamp({"shown":p.frame()})
    if len(p.books)<2:
        assert out["other"]<0 and sub==normal
        return out
    current=p.books[1]
    current_view=pre.older.trace(current)
    out["original"]=w.stamp(current[:224])
    def usable(j):
        a=chapter[j][2]["visits"][2]
        changed=a["sent"]
        return changed if (a["submitted"] and changed and changed[:224]!=current[:224]
            and not torch.equal(pre.older.trace(changed),current_view)) else None
    if out["other"]>=0:
        assert out["other"]!=k and out["other"]==pre.donor(chapter,k)
        story=usable(out["other"])
        assert story is not None
        out["replacement"]=w.stamp(story[:224])
        return out
    assert sub==normal
    blocked=pre.donor(chapter,k)
    assert blocked<0 or usable(blocked)is None
    for d in range(1,len(chapter)):
        j=(k+d)%len(chapter)
        story=usable(j)
        if story is not None:
            out["added"]=j
            break
    else:return out
    assert story and out["added"]!=k
    out["replacement"]=w.stamp(story[:224])
    assert out["original"]!=out["replacement"]
    for swap in ((1,0)if rev else(0,1)):
        t,p=openview()
        assert p.books[1]==current
        oldpages=list(p.books)
        if swap:
            changed=p.books.copy()
            changed[1]=story
            p.show(changed)
        assert out["screen"]==original.stamp({"shown":p.frame()})
        assert all(a==b for j,(a,b)in enumerate(zip(oldpages,p.books,strict=True))if j!=1)
        assert p.books[1]==(story if swap else current)
        _,_,q=lab.runturn(net,t,p,atlas,reverse=rev)
        q=json.loads(json.dumps(q,allow_nan=False))
        if not swap:
            assert q==normal
            out["twin"]=w.stamp(q)
        else:out["extra"]=mark(q)
    return out


def run(h,i,a,stage):
    assert sys.flags.isolated and not sys.flags.optimize
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    assert i in (1,2,3)and a in ("rc","gru")and stage in ("check","exam","replay")
    room(h)
    start=monotonic()
    prev=fit.root(h,i)/a
    parent=hp.site(h,i)/"off"
    src=w.read(prev/"exam.json")["proof"]
    v=w.read(parent/"exam.json")["proof"]
    assert src==w.read(prev/"replay.json")["proof"] and src["scripts"]==old.scripts()
    assert v==w.read(parent/"replay.json")["proof"] and v["scripts"]==hp.scripts()
    assert v["arm"]=="off"and v["seed"]==src["seed"]==i and src["kind"]==a
    for phase in ("exam","replay"):assert w.digest(parent/(phase+".json"))==src[phase]
    net,_,receipt=hp.system.retrieve(h,i,"off")
    face=receipt["earlier"]["face"]
    atlas,digest=hp.desk.surface.atlas(h)
    assert digest==v["atlas"] and receipt["policy"]==v["policy"]==src["policy"]
    assert fit.attach(h,i,a,net)==src["fit"]
    fixture=stage=="check"
    rev=stage=="replay"
    proof=dict(seed=i,arm=a,source=w.digest(prev/"exam.json"),replay=w.digest(prev/"replay.json"),
               policy=src["policy"],fit=src["fit"],cases={},scripts=scripts())
    for form in (reversed(cases.PANELS)if rev else cases.PANELS):
        chapter=pre.prepare(parent,v,atlas,form)
        for k in (reversed(chapter)if rev else chapter):
            room(h)
            tag=chapter[k][1]
            entry=trial(net,atlas,face,prev,chapter,k,rev,src,fixture)
            proof["cases"][tag]=entry
            if fixture and (entry["added"]>=0 or (i!=3 and k==1)):
                assert trial(net,atlas,face,prev,chapter,k,True,src,fixture)==entry
                print("DOGEARX",i,a,"fixture",tag,entry["other"],entry["added"])
                return
    assert not fixture and len(proof["cases"])==16
    f=site(h,i,a)
    f.mkdir(exist_ok=True,parents=True)
    if rev:assert proof==w.read(f/"exam.json")["proof"]
    dest=f/(stage+".json")
    if dest.exists():assert w.read(dest)["proof"]==proof
    else:w.write(dest,dict(proof=proof,seconds=monotonic()-start))
    print("DOGEARX",i,a,stage,round(monotonic()-start,2))


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.no_grad():run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3],sys.argv[4])
