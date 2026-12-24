"""Assemble one frozen HOMEPORT companion and verify both source identities."""
from pathlib import Path
from zipfile import ZipInfo,ZipFile,ZIP_STORED
from hashlib import sha256
from time import monotonic
import shutil
import json
import os
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import homeport_cell as actor
import homeport_cases as cases
import scrollback_run as sc
import braidr_run as revised
import storymark_port as base
from storymark_turn import (desk,live,post,ready,restore,original,packed,panel,page,room,world)
from scrollback_world import Desk
from braidr_run import c,w


def scripts():
    return {**sc.scripts(),**revised.original.train.scripts(),
            **{k:w.digest(Path(__file__).with_name(k+".py"))for k in
                ("homeport_port","homeport_cell","homeport_cases","braidr_run","braid_run",
                 "inrush_run","sourceview_cell","scrollback_cell","scrollback_turn")}}


def site(h,i):return h/f"v2homeport{i}"


def raw(net):
    return b"".join(q.detach().cpu().numpy().astype("<f4",copy=False).tobytes()for q in net.parameters())


def install(part,data,seal):
    if sha256(data).hexdigest()!=seal:raise ValueError("module proof")
    vector=torch.from_numpy(np.frombuffer(data,"<f4").copy())
    assert vector.isfinite().all()and vector.numel()==sum(q.numel()for q in part.parameters())
    torch.nn.utils.vector_to_parameters(vector,part.parameters())
    assert w.flat(part)==seal
    return part.requires_grad_(False).eval()


def build(h,i):
    root=site(h,i)
    root.mkdir(exist_ok=True)
    prefix=base.site(h,i,"rc")
    rec=w.read(prefix/"assembled.json")
    anchor=prefix/"sealed.zip"
    assert rec["files"]==base.scripts()and rec["seed"]==i and rec["kind"]=="rc"
    assert rec["policy"]==w.digest(anchor)
    check=w.read(prefix/"write.json")["proof"]
    assert check==w.read(prefix/"rewrite.json")["proof"]and check["files"]==sc.author.scripts()
    compass,meta=sc.fit.load(h,i,"rc")
    assert rec["parts"]["gate.f32"]==meta["decoder"]
    blobs={"compass.f32":raw(compass)}
    source={}
    # Verify the previous writer, gate and roles without packaging any
    # duplicate writer, optimizer, work history or calibration answer.
    reference,_,_,receipt=revised.load(h,i,"twice")
    assert w.flat(reference.writer)==receipt["parent"]
    for a in ("twice","once","gru"):
        if a=="twice":layer=reference.layer
        else:
            key=revised.original.root(h,i,a)
            lesson=w.read(key/"fit.json")["proof"]
            before=w.read(key/"pre.json")["proof"]
            assert lesson["plan"]==before["plan"] and lesson["origin"]==w.digest(key/"pre.json")
            assert before["trace"][100:]==lesson["trace"][:10]
            assert lesson["plan"]["arm"]==a and lesson["plan"]["seed"]==i
            assert lesson["plan"]["scripts"]==revised.original.train.scripts()
            layer=c.create(i,a,reference.writer.interaction.cols)
            w.load_flat(key/"extra.f32",layer,layer.count,lesson["trained"])
        src=revised.original.root(h,i,a)/"fit.json"
        blobs[a+".f32"]=raw(layer)
        source[a]=dict(count=layer.count,fit=w.digest(src),returning=w.flat(layer))
    net,pair,info=base.retrieve(h,i,"rc")
    assert info==rec and w.flat(net.clock.net)==receipt["parent"]
    assert list(net.sensor.table)==list(reference.lex)
    for role in ("net","permission","pref"):
        old=getattr(net.readout,role)
        other=getattr(reference.port,role)
        assert old.state_dict().keys()==other.state_dict().keys()
        assert all(torch.equal(q,other.state_dict()[k])for k,q in old.state_dict().items())
    assert torch.equal(reference.layer.cols,net.clock.net.interaction.cols)
    netid=w.flat(net.clock.net)
    known=dict(seed=i,earlier=rec,inrush=receipt["calibration"],parent=netid,
        links=w.flat(net.readout.net),gate=w.flat(net.readout.permission),spelling=w.flat(net.readout.pref),
        authors=source,consult=w.stamp(meta),navigation=compass.n,role_state=actor.EXTRA,
        book=w.stamp(list(reference.lex)),first=w.stamp(check),files=scripts())
    assert w.flat(compass)==meta["models"]["rc"]["after"]
    # One file per seed and fitted return. Off, raw and normal share
    # exactly the same file. Other returned currents are separate controls.
    index={}
    for a in source:
        target=root/(a+".zip")
        tmp=target.with_suffix(".pending")
        entries={"compass.f32":blobs["compass.f32"],"role.f32":blobs[a+".f32"]}
        seals={k:sha256(v).hexdigest()for k,v in entries.items()}
        sign={**known,"arm":a,"parts":seals}
        if not target.exists():
            with ZipFile(tmp,"x",compression=ZIP_STORED)as arch:
                with arch.open(ZipInfo("body.zip"),"w")as out,anchor.open("rb")as inp:
                    shutil.copyfileobj(inp,out,1048576)
                for k,v in entries.items():arch.writestr(ZipInfo(k),v)
            assert not target.exists()
            tmp.rename(target)
        with ZipFile(target)as arch:
            assert all(arch.read(k)==v for k,v in entries.items())
            with arch.open("body.zip")as z:assert sha256_stream(z)==rec["policy"]
        sign.update(policy=w.digest(target),bytes=target.stat().st_size)
        index[a]=sign
    return index


def sha256_stream(z):
    sig=sha256()
    for block in iter(lambda:z.read(1048576),b""):sig.update(block)
    return sig.hexdigest()


def retrieve(h,i,a,index=None):
    root=site(h,i)
    arm=a if a in ("gru","once")else"twice"
    if index is None:index=w.read(root/"port.json")["index"]
    rec=index[arm]
    assert rec["arm"]==arm and rec["seed"]==i and rec["files"]==scripts()
    src=root/(arm+".zip")
    if w.digest(src)!=rec["policy"]:raise ValueError("bundle proof")
    with ZipFile(src) as z:
        assert z.namelist()==["body.zip","compass.f32","role.f32"]
        with z.open("body.zip")as body:
            net,pair=live.unpack(live.Source(body),rec["earlier"])
        compass=install(actor.c.make(i,"rc"),z.read("compass.f32"),rec["parts"]["compass.f32"])
        layer=install(c.create(i,arm,net.clock.net.interaction.cols),z.read("role.f32"),rec["parts"]["role.f32"])
    assert w.flat(layer)==rec["authors"][arm]["returning"]
    assert w.flat(net.clock.net)==rec["parent"]
    assert w.flat(net.readout.net)==rec["links"] and w.flat(net.readout.permission)==rec["gate"]
    assert w.flat(net.readout.pref)==rec["spelling"]and w.stamp(list(net.sensor.table))==rec["book"]
    return actor.attach(net,layer,compass,a),pair,rec



def contract(h,i,index):
    atlas,seal=desk.surface.atlas(h)
    net,pair,rec=retrieve(h,i,"off",index)
    face=rec["earlier"]["face"]
    source,other,_=base.retrieve(h,i,"rc")
    assert net.clock.buf.shape[1]==source.clock.buf.shape[1]+actor.EXTRA
    details=[]
    heads=[]
    old=last=None
    for name in cases.PANELS:
        for k,task in enumerate(cases.cases(name)):
            p=Desk(atlas,*page(atlas,face,task,0))
            v=panel(atlas,p)
            a=actor.start(net,live.initial(net,pair))
            x=live.initial(source,other)
            pixels=p.frame().copy()
            assert live.older.marker(pixels)
            for age in (1,0):
                rgb=pixels.copy()
                if not age:rgb[90:94,60:710]=255
                command,nxt,postitem,_=actor.tick(net,rgb,a,v,age)
                assert not command.any()and postitem is None
            left,sent,item,facts=actor.tick(net,pixels,a,v)
            right,original_state,ref=live.tick(source,pixels,x,pane=v)
            assert facts is None and np.array_equal(left,right)
            assert item is not None and base.actor.equal(item,ref)
            assert base.actor.equal(item,net.sensor.encode(p.message))
            for key in ("decision","current"):
                assert np.array_equal(getattr(sent.person,key),getattr(original_state,key))
            cur=sent.person.core.working.speech
            older=original_state.core.working.speech
            assert torch.equal(cur.author[:,actor.EXTRA:],older.author)
            assert all(torch.equal(g,x)for g,x in zip(cur[1:],older[1:],strict=True))
            # A second observation of the same image is independent of
            # hidden targets and text. Age and missing marker were tested above.
            p.wish="ignore this"
            p.message="not the image"
            p.button=(30,40)
            p.frame_at=(10,10,22)
            again,worldstate,z,debug=actor.tick(net,pixels.copy(),a,v.copy())
            assert np.array_equal(left,again)and base.actor.equal(item,z)
            expected=original.stamp(packed(sent.person,p,[]))
            assert expected==original.stamp(packed(worldstate.person,p,[]))
            assert np.array_equal(sent.search.volts,worldstate.search.volts)
            heads.append(expected)
            # Emulate post edges only to check layout across previous
            # activity. No delivered-turn or performance credit for this.
            for line,slot in task["posts"]:
                message=net.sensor.encode(line)
                assert message is not None
                active=source.readout
                last=actor.welcome(net,a.person.core.working._replace(speech=last),message,v)
                old=live.older.collect(source,v,other,live.older.begin(source,old,message),message,old)
                assert torch.equal(last.author[:,actor.EXTRA:],old.author)
                assert all(torch.equal(j,t)for j,t in zip(old[1:],last[1:],strict=True))
                details.append(revised.freeze(last.author))
    return dict(atlas=seal,posts=len(details),frames=len(heads),ids=w.stamp(details),entered=w.stamp(heads),
                author=net.clock.buf.numel(),parity=1,age=1,blind=1)


def run(h,i):
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()and sys.flags.isolated and not sys.flags.optimize
    room(h)
    assert i in (1,2,3)
    t=monotonic()
    index=build(h,i)
    proof=dict(index=index,tests=contract(h,i,index))
    out=site(h,i)/"port.json"
    if out.exists():assert w.read(out)==proof
    else:w.write(out,proof)
    print("HOMEPORT",i,proof["tests"],w.digest(out),round(monotonic()-t,2),flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.no_grad():run(Path(sys.argv[1]).resolve(),int(sys.argv[2]))
