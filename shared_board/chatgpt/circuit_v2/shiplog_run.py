"""SHIPLOG. One sealed twice-returning writer in the marked simulator."""
from pathlib import Path
from time import monotonic
from hashlib import sha256
from zipfile import ZipFile,ZipInfo,ZIP_STORED
import sys,os,json
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import firsttell_run as direct
import shipyard_run as yard
from shipyard_run import (system,desk,lab,hp,case,cases,w,room,signed,live,PHASES,actor)
from shipmate_port import install,make,c

READERS=dict(forward="revision_pair",reverse="revision_pair")
ROLE="role.f32"


def scripts():
    return {**yard.scripts(),"shiplog_run":w.digest(Path(__file__)),
             "firsttell_run":w.digest(Path(direct.__file__))}


def site(h,i):return h/f"v2shiplog{i}"


def facts(h,i,a):
    assert a in READERS and i in (1,2,3)
    root=direct.root(h,i,a)
    p,q=[w.read(root/(m+".json"))["proof"]for m in PHASES]
    assert p==q and p["arm"]==a and p["seed"]==i
    assert all(w.digest(Path(__file__).with_name(n+".py"))==sig for n,sig in p["scripts"].items())
    assert p["head"]==w.digest(root/"extra.f32")and p["trained"]==w.digest(root/"fit.json")
    assert p["head"]!=p["reference"]["head"]
    return p


def ingredient(h,i,a):
    folder=system.site(h,i)/READERS[a]
    p=facts(h,i,a)
    meta=w.read(folder/"port.json")
    assert meta["arm"]==READERS[a]and meta["seed"]==i and meta["scripts"]==system.scripts()
    assert meta["parts"][ROLE]==p["reference"]["head"] and meta["source"]["parent"]==p["parent"]
    assert meta["policy"]==w.digest(folder/"policy.zip")
    return meta,p,folder


def build(h,i,a):
    room(h)
    base,p,folder=ingredient(h,i,a)
    net,_,_,m=direct.load(h,i,a)
    assert all(p[k]==v for k,v in m.items())
    role=system.raw(net.layer)
    assert role==(direct.root(h,i,a)/"extra.f32").read_bytes()
    assert net.layer.kind=="twice"and w.flat(net.writer)==base["source"]["parent"]
    del net
    dest=site(h,i)/a
    dest.mkdir(parents=True,exist_ok=True)
    parts={**base["parts"],ROLE:p["head"]}
    single=dest/"policy.zip"
    if not single.exists():
        with ZipFile(folder/"policy.zip")as before,ZipFile(single,"x",compression=ZIP_STORED,allowZip64=False)as dst:
            assert set(before.namelist())==set(parts)
            for key in before.namelist():
                sig=sha256()
                with dst.open(ZipInfo(key),"w")as out,before.open(key)as original:
                    if key==ROLE:
                        assert len(role)==before.getinfo(key).file_size
                        sig.update(role)
                        out.write(role)
                    else:
                        while buf:=original.read(1<<20):
                            sig.update(buf)
                            out.write(buf)
                assert sig.hexdigest()==parts[key]
    assert single.stat().st_size==(folder/"policy.zip").stat().st_size
    info=dict(base,arm=a,reader_id=READERS[a],policy=w.digest(single),parts=parts,
              scripts=scripts(),previous=base["policy"],receipt=w.digest(folder/"port.json"),
              direct=w.digest(direct.root(h,i,a)/"replay.json"))
    assert info["policy"]!=info["previous"]
    rec=dest/"port.json"
    if not rec.exists():w.write(rec,info)
    assert w.read(rec)==info
    print("SHIPLOG",i,a,"one changed part",len(role)//4,flush=True)


def load(h,i,method):
    a=READERS[method]
    prefix=site(h,i)/method
    style="normal"
    base,p,folder=ingredient(h,i,method)
    info=w.read(prefix/"port.json")
    single=prefix/"policy.zip"
    assert info["scripts"]==scripts()and info["seed"]==i and info["arm"]==method
    assert info["previous"]==base["policy"] and info["receipt"]==w.digest(folder/"port.json")
    assert info["direct"]==w.digest(direct.root(h,i,method)/"replay.json")
    assert info["parts"]=={**base["parts"],ROLE:p["head"]}
    assert info["source"]==base["source"]and info["device"]==base["device"]
    assert info["policy"]==w.digest(single)
    parts=info["parts"]
    def get_bytes(z,k):
        data=z.read(k)
        assert sha256(data).hexdigest()==parts[k]
        return data
    with ZipFile(single)as z:
        assert sorted(parts)==sorted(z.namelist())and z.testzip()is None
        src=info["source"]
        with z.open("author.npz")as b:
            net,pair,seed,_=live.older.load(live.Source(b),src["earlier"]["author"],"seal")
        assert i==seed
        net.contacts=live.choice.WordField(json.loads(get_bytes(z,"words.json")))
        assert list(net.sensor.table)==list(net.contacts.layout)
        net.paper=live.picture.Pen(np.frombuffer(get_bytes(z,"paper.f32"),"<f4").copy(),i,"live")
        def setpart(m,k):
            key=k+".f32"
            return install(m,get_bytes(z,key),parts[key])
        v=actor.Ordered(setpart(make(i,a),"reader"))
        v.device=setpart(v.device,"device")
        net.choice=v.requires_grad_(False).eval()
        assert w.flat(net.choice.device)==info["device"]
        compass=setpart(actor.c.make(i,"rc"),"compass")
        layer=setpart(c.create(i,"twice",net.clock.net.interaction.cols),"role")
        assert w.flat(net.clock.net)==src["parent"] and w.flat(net.readout.net)==src["links"]
        assert w.flat(net.readout.permission)==src["gate"] and w.flat(net.readout.pref)==src["spelling"]
        net=actor.prev.attach(net,layer,compass,style)
        net.dog=setpart(actor.old.make(i,"rc"),"inspect")
        net.dog_control="normal"
    assert w.flat(net.clock.net.roles)==p["head"]
    return net,pair,info


@torch.no_grad()
def run(h,i,a,phase):
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()and sys.flags.isolated and not sys.flags.optimize
    room(h)
    if phase=="build":return build(h,i,a)
    assert i in (1,2,3)and a in READERS and phase in (*PHASES,"check")
    t0=monotonic()
    root=site(h,i)/a
    root.mkdir(parents=True,exist_ok=True)
    mode="normal"
    arm=READERS[a]
    net,pair,receipt=load(h,i,a)
    face=receipt["source"]["earlier"]["face"]
    atlas,seal=desk.surface.atlas(h)
    q=root/"port.json"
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
    if phase!="check":proof["smoke"]=w.digest(root/"check.json")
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
                sample=dict(seed=i,arm=a,policy=receipt["policy"],observation=record["layout"],value=w.stamp(record),probes=count,scripts=scripts())
                temp=root/"check.json"
                if not temp.exists():w.write(temp,sample)
                assert w.read(temp)==sample
                print("SHIPLOG rehearsal",i,a,count,round(monotonic()-t0,2),flush=True)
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
        print("SHIPLOG",i,a,phase,key,len(val["visits"]),n,round(monotonic()-t0,2),flush=True)
    file=root/(phase+".json")
    if again:assert proof==w.read(root/"exam.json")["proof"]
    if file.exists():assert w.read(file)["proof"]==proof
    else:w.write(file,dict(proof=proof,seconds=monotonic()-t0))


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.no_grad():run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),*sys.argv[3:])
