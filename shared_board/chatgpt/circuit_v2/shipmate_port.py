"""SHIPMATE. Exact local weight-only packaging. No examiner needed by the running policy."""
from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile,ZipInfo,ZIP_STORED
import sys,os,json
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import shipmate_cell as actor
import dogear_fit as dog
import portvoice_run as earlier
import twinhold_cell as unit
from portvoice_run import hp,w,room,live
from homeport_port import raw,install,original,c

ARMS=("reference","revision_pair","original_ordered","revision_gru")


def site(h,i):return h/f"v2shipmate{i}"


def scripts():
    return {**earlier.scripts(),**dog.scripts(),
        **{a:w.digest(Path(__file__).with_name(a+".py"))for a in ("shipmate_port","shipmate_cell")}}


def make(i,a):
    assert a in ARMS[1:]
    v=a.split("_")[1]
    return unit.Node(i,v)if v=="pair"else actor.clause.create(i,v)


def load(h,i,a,style="off"):
    assert i in (1,2,3)and a in ARMS and style in ("off","normal")
    prefix=site(h,i)/a
    info=w.read(prefix/"port.json")
    single=prefix/"policy.zip"
    assert info["scripts"]==scripts()and info["seed"]==i and info["arm"]==a
    assert w.digest(single)==info["policy"]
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
        if a=="reference":
            net.choice=setpart(live.choice.make(i,"rc"),"gate")
        else:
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
    return net,pair,info


def build(h,i,a):
    assert i in (1,2,3) and a in ARMS
    prefix=site(h,i)/a
    prefix.mkdir(parents=True,exist_ok=True)
    root=earlier.site(h,i)
    receipt=w.read(root/"exam.json")["proof"]
    assert receipt==w.read(root/"replay.json")["proof"]and receipt["scripts"]==earlier.scripts()
    model,pair,src=hp.system.retrieve(h,i,"off")
    assert receipt["seed"]==i and receipt["policy"]==src["policy"]
    verify=dog.attach(h,i,"rc",model)
    blobs=dict()
    blobs["inspect.f32"]=raw(model.dog)
    device=w.flat(model.choice.device)
    if a=="reference":
        blobs["gate.f32"]=raw(model.choice)
        count=sum(v.numel()for v in model.choice.parameters())-sum(v.numel()for v in model.choice.device.parameters())
    else:
        m=make(i,a)
        line=(earlier.staged.site(h,i)/(a+".f32")).read_bytes()
        assert earlier.staged.stamp_from_bytes(line)==receipt["hashes"][a]
        assert len(line)==m.n*4
        blobs["device.f32"]=raw(model.choice.device)
        blobs["reader.f32"]=line
        count=m.n
    del model
    sealed=prefix/"policy.zip"
    tmp=prefix/"building.zip"
    parts={}
    with ZipFile(hp.site(h,i)/"twice.zip")as before:
        for key in ("compass.f32","role.f32"):
            blobs[key]=before.read(key)
            assert sha256(blobs[key]).hexdigest()==src["parts"][key]
        with before.open("body.zip")as inner,ZipFile(inner)as z:
            for key in ("words.json","paper.f32"):
                blobs[key]=z.read(key)
                assert sha256(blobs[key]).hexdigest()==src["earlier"]["parts"][key]
            with ZipFile(tmp,"x",compression=ZIP_STORED,allowZip64=False)as out:
                digest=sha256()
                with out.open(ZipInfo("author.npz"),"w")as wtr,z.open("author.npz")as rdr:
                    while block:=rdr.read(1<<20):
                        digest.update(block)
                        wtr.write(block)
                parts["author.npz"]=digest.hexdigest()
                assert parts["author.npz"]==src["earlier"]["author"]
                for name,v in blobs.items():
                    out.writestr(ZipInfo(name),v)
                    parts[name]=sha256(v).hexdigest()
    if sealed.exists():
        assert w.digest(tmp)==w.digest(sealed)
        tmp.unlink()
    else:tmp.rename(sealed)
    info=dict(policy=w.digest(sealed),parts=parts,reader=count,device=device,dog=verify,seed=i,arm=a,
              scripts=scripts(),source=src,portvoice=w.digest(root/"replay.json"))
    q=prefix/"port.json"
    if q.exists():assert w.read(q)==info
    else:w.write(q,info)
    net,pair,record=load(h,i,a)
    assert record==info
    print("SHIPMATE",i,a,count,"ok",flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    h=Path(sys.argv[1]).resolve()
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve() and sys.flags.isolated and not sys.flags.optimize
    room(h)
    with torch.no_grad():build(h,int(sys.argv[2]),sys.argv[3])
