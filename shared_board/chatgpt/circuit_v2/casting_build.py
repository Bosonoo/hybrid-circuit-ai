"""CASTING. Assemble one actor using the fitted components rather than old exam outcomes.

The historical sequence remains unchanged. Only equivalent numerical contacts
are eligible. No new answer or behaviour label and no patch to the policy.
"""
from pathlib import Path
import os
import sys
import time
from shutil import disk_usage
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lifecase_run import sw,air,stamp,read,digest,store,atomic
import lifecase_run as pack
import lifecase_gru as control
import glanceback_build as g
import paperkey_build as paper
import paperkeyr_build as optics
import liveinkr_draft as optical
from samewindow_run import pc
import keepwatch_live as brake

FAMILY=("barebriefbase","onceballadlarge","bareequalres")


def host(a):
    assert a in FAMILY
    return control if a=="bareequalres" else pack.l


def location(h,a,i):
    assert a in FAMILY and i in (1,2,3)
    p=h/("v2casting"+a+str(i))
    assert p.resolve()==p
    return p


def files():
    return {**pack.stages(),**{k:digest(Path(__file__).with_name(k+".py"))for k in
        ("lifecase_gru","casting_build","paperkey_build","paperkeyr_build","glanceback_build",
         "liveinkr_draft","underline_run","flyleafr_run","flyleaf_run","patchcord_run")}}


def spelling(h,p,a,i,pins,proof):
    u=g.u
    home=u.r.folder(h,a,i,"local")
    revision=u.revised.folder(h,a,i,"local")
    prior=read(home/"settings.json")
    cfg=u.config(prior,u.db.restart(revision))
    proof["spelling_parent"]=digest(home/"settings.json")
    assert cfg["kind"]=="local" and cfg["seed"]==i
    out=p/"teach"
    out.mkdir(exist_ok=True)
    store(out/"settings.json",cfg)
    if not (out/"spell.json").exists():
        assert not (out/"spell.pt").exists()
        material=u.r.prepare(pins,u.course())
        address=u.tag_positions(u.course())
        assert u.correct(material[0],material[2],address[0])
        u.train(out,cfg,"spell",material,address)
    learned=u.r.restored(out,cfg,"spell")
    proof["contact"]=u.r.checksum(learned)
    assert proof["contact"]==read(out/"spell.json")["flat"]
    older=u.folder(h,a,i,"local")/"spell.json"
    if older.exists():
        assert read(older)["flat"]==proof["contact"]
    return learned


def writing(h,p,a,i,proof):
    reader,port,r=g.book.inherited(h,a,i,"open")
    proof["writer"]=pc.early.book.checksum(reader.net)
    assert r==read(g.u.r.folder(h,a,i,"local")/"settings.json")["inputs"]
    front=g.previous.previous
    lib=front.library
    pins=lib.Pins(reader.net.embedding.weight,port)
    auxiliary=spelling(h,p,a,i,pins,proof)
    polarity=lib.fit.restore(h,i,"ordered",lib.fits(h,i))
    author=front.Select(reader,port,pins,g.release.Return(auxiliary),polarity)
    light,_=lib.load(h/"v2keywaylens","lines")
    atlas,_=lib.atlas(h)
    return author,port,light,atlas,auxiliary


def assembly(h,p,a,i,proof):
    author,port,light,atlas,auxiliary=writing(h,p,a,i,proof)
    mission,_,_=g.control.train(port,g.practice())
    contact,_,_=g.control.train(port,g.task.practice())
    back=read(g.control.folder(h,a,i)/"settings.json")
    assert back["pins"]==g.digest_array(contact.numpy())
    prev=g.previous.previous.folder(h,a,i)
    coeff=read(prev/"fit.json")["weights"]["learned"]
    proof["word_read"]=digest(prev/"fit.json")
    proof["routing"]=back["pins"]
    # Same practice rows as the two FLYLEAF fits. Never consult their held visits.
    policy=g.policy
    before=policy.first
    frozen=before.study(h,a,i,before.config(h,a,i))["weights"]
    recent=policy.exam.train(policy.pieces(h))
    weights=dict(frozen=frozen,charge=recent)
    old=policy.folder(h,a,i)/"fit.json"
    if old.exists():assert stamp(weights)==stamp(read(old)["weights"])
    proof["selection"]=stamp(weights)
    kind="gru"if a=="bareequalres"else"rc"
    start=g.body.Desk(h,i,kind,author,contact,coeff,back["blank_slope"],
        frozen["early"],recent["ordered"],"own",word=auxiliary,mission=mission,compare=False)
    assert np.array_equal(start.w,light["light"])and start.proof==back["hand"]
    proof["motor"]=stamp(start.proof)
    k=paper.kind(a)
    source,learned,_=paper.parts(h,a,i)
    proof["visual"]=digest(source/"contact.json")
    contacts={"joint":torch.tensor(learned["weights"]["joint"],dtype=torch.float64)}
    slow=paper.probe.restore(h,i,k)
    slope,_=paper.fit(port)
    modes={}
    sense=optics.study.folder(h,i,k)
    proof["detail"]=digest(sense/"fit.json")
    page=torch.tensor(read(sense/"fit.json")["heads"]["joint"]["contact"])
    assert page.shape==(32,)and torch.isfinite(page).all()
    end=optics.Reader(slow,"joint",page)
    for action in ("own","deny"):
        # Both numerical constructions are required by the unmodified
        # contact fitter. Only the own branch survives inside the actor.
        origin=start
        if action=="deny":
            origin=g.body.Desk(h,i,kind,author,contact,coeff,back["blank_slope"],
                frozen["early"],recent["ordered"],"deny",word=auxiliary,mission=mission,compare=False)
        desk=paper.cell.Desk(origin,slow,contacts,slope[0],True,False)
        desk.slow=end
        modes["select",action]=g.Hand(desk)
    base=optical.connect(h,a,i,"select",modes,"matched","joint")["select","own"]
    protocol=pc.later.folder(h,a,i)
    settings=read(protocol/"settings.json")
    assert settings["source"]["sha256"]==proof["writer"]
    assert settings["contact"]==pc.hash_tensor(base.desk.route_weights)
    assert read(protocol/"restart.json")==pc.later.repeat(protocol,read(protocol/"result.json"))
    proof["wire"]=digest(protocol/"fit.json")
    current=pc.later.restore(protocol,digest(protocol/"settings.json"))["actual"]
    hand=pc.Hand(pc.Desk(base.desk,current))
    # Load just the RC stop contact.
    q=brake.small.folder(h,i)
    rec=read(q/"fit.json")
    assert rec["contact"]==digest(q/"fit.pt")
    proof["hold"]=rec["contact"]
    data=torch.load(q/"fit.pt",map_location="cpu",weights_only=True)
    assert data["seal"]==rec["seal"]and data["step"]==brake.small.c.STEPS
    stop=brake.small.init(i)["rc"]
    stop.load_state_dict(data["weights"]["rc"])
    stop.eval().requires_grad_(False)
    assert brake.small.hashed(stop.state_dict())==rec["saved"]["rc"]["model"]
    return hand,stop,atlas


def build(h,a,i):
    assert g.old.LOCK==g.task.lock()
    start=time.monotonic()
    p=location(h,a,i)
    # For seeds after the reference, insist on the three archived matches.
    if i>1:
        for name in FAMILY:
            ref=location(h,name,1)
            receipt=read(ref/"verified.json")
            assert receipt["exact"] and receipt["files"]==stamp(files())
            assert receipt["setup"]==digest(ref/"settings.json")
    p.mkdir(exist_ok=True)
    sources={}
    model=host(a)
    hand,brakes,atlas=assembly(h,p,a,i,sources)
    data=model.gather(hand,brakes,a,(h/"v2books/edition1/alphabet.json").read_bytes())
    fp=model.fingerprint(data)
    assert model.ALPHABET==pack.l.ALPHABET
    actor=model.Visitor(hand,brakes)
    test=pack.check_orig(actor,atlas,i)
    orig=pack.folder(h,a,i)
    exact=False
    if (orig/"settings.json").exists():
        old=read(orig/"settings.json")
        x,y=pack.cradle(orig)
        stored=model.tensors(x,old["checkpoint"])
        assert set(stored)==set(data)
        different=[key for key,v in stored.items() if v.shape!=data[key].shape or
          v.dtype!=data[key].dtype or v.tobytes()!=data[key].tobytes()]
        assert not different,different[:8]
        assert old["content"]==fp and old["control"]==test
        assert digest(y)==old["font"] and np.array_equal(np.load(y,allow_pickle=False),atlas)
        del stored
        exact=True
    assert exact or i>1
    path,font=pack.cradle(p)
    if not path.exists():atomic(path,lambda tmp:model.write(tmp,data))
    def write(x):
        with x.open("xb")as f:np.save(f,atlas,allow_pickle=False)
    if not font.exists():atomic(font,write)
    mark=digest(path)
    assert model.fingerprint(model.tensors(path,mark))==fp
    assert np.array_equal(atlas,np.load(font,allow_pickle=False))
    cfg=dict(seed=i,actor=a,arrays=len(data),checkpoint=mark,content=fp,font=digest(font),
             files=files(),origins=sources,checks=test,torch=str(torch.__version__),size=path.stat().st_size)
    sign=store(p/"settings.json",cfg)
    print("Built",a,i,len(data),fp[:16],int(exact),round(time.monotonic()-start,2),flush=True)
    store(p/"built.json",dict(exact=int(exact),setup=sign,
          original=digest(orig/"settings.json") if exact else ""))


def verify(h,a,i):
    model=host(a)
    p=location(h,a,i)
    pack.restrict(h,p)
    cfg=read(p/"settings.json")
    v=read(p/"built.json")
    assert cfg["actor"]==a and cfg["seed"]==i and cfg["files"]==files()
    assert v["setup"]==digest(p/"settings.json") and (i>1 or v["exact"]==1)
    path,font=pack.cradle(p)
    x=model.load(path,cfg["checkpoint"])
    assert digest(font)==cfg["font"]
    atlas=np.load(font,allow_pickle=False)
    assert pack.check_orig(x,atlas,i)==cfg["checks"]
    test=model.load(path,cfg["checkpoint"],"airlock")
    air.check(test,atlas,i)
    store(p/"verified.json",dict(**v,files=stamp(files()),content=cfg["content"]))
    print("Reopened",a,i,cfg["content"][:16],v["exact"],flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    home=Path(sys.argv[1]).resolve()
    assert home==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    assert disk_usage(home).free>15*2**30
    {"build":build,"verify":verify}[sys.argv[4]](home,sys.argv[2],int(sys.argv[3]))
