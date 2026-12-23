"""Check the two inherited remote fits against the signed-off course.

Local evidence only. The explicit export option writes parameters to a dedicated private
file after checking source, course, ancestry and active model. No transfer or provider calls.
"""
from pathlib import Path
import ast
from hashlib import sha256
import json
import os
import sys
import tarfile

sys.path.insert(0,str(Path(__file__).resolve().parent))
import books_source as public
from book_library import NEW
from book_extra import EXTRA as extra
from book_supplement import EXTRA as more

PIN="750b78230e1d4f1b3be8ba2a05108a4d277a1754a1036fbf84ab3fedcd0bb900"
ALPHA="c195c05fc4e8e3008ec03a84c667368a20be9ebbe4385627f11608446ee903d8"
RAW="""chat0 chat1 chat2 chat3 chatdev cosmos0 cosmos1 craft daily dailydev fiction long novelty0
requests sample shelf0 shelf1 shelf2 shelf3 shelf4 shelf5 shelf6 shelf7 shelf8 simple simpleread turnheld turntrain""".split()
TITLES=("chat","fiction","lessons")
REPLAY=("discussion_000","library_000","changes_000","castclean_000")
SOURCE=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def sig(cfg):
    return sha256(json.dumps(cfg,sort_keys=True,allow_nan=False).encode()).hexdigest()


def digest(path):
    assert path.is_file() and not path.is_symlink() and path.resolve()==path
    return public.fingerprint(path)


def shelf():
    # Read the nine-shard catalogue without importing a training stack.
    ns={}
    def get(u):
        if isinstance(u,ast.Name):
            return ns[u.id]
        if isinstance(u,ast.Tuple):
            return tuple(get(y)for y in u.elts)
        if isinstance(u,ast.Dict):
            return {get(x):get(y)for x,y in zip(u.keys,u.values,strict=True)}
        return ast.literal_eval(u)
    for row in ast.parse((SOURCE/"book_shelves.py").read_bytes()).body:
        if isinstance(row,ast.Assign) and row.targets[0].id in ("SOURCE","ADDITIONS"):
            ns[row.targets[0].id]=get(row.value)
    return ns["ADDITIONS"]


def source_inventory(h):
    assert h==public.HOME.resolve()
    public.SOURCES.update({**NEW,**extra,**more,**shelf()})
    pins={name:public.SOURCES[name][3] for name in RAW}
    assert len(pins)==28 and sig(pins)==PIN
    count=0
    for k in RAW:
        p=public.check(k)
        assert p.resolve().parent==h/"v2books" and p.resolve()==p
        count+=p.stat().st_size
    prepared={}
    for name in ["shelf%d_chapters"%i for i in range(9)]+["lantern_training_scenes"]:
        p=h/"v2books"/(name+".jsonl")
        assert digest(p)==p.with_suffix(".sha").read_text(encoding="ascii")
        prepared[name]=digest(p)
    assert sig(prepared)=="119c620847077cc1ecc96ff226738a76ff338d397be716bc303b8ebb51ba399b"
    return dict(raw=PIN,bytes=count,downloads=len(pins),derived=sig(prepared),caches=len(prepared))


def book(folder,key):
    j=read(folder/(key+".json"))
    path=folder/(key+".u16")
    assert j["name"]==key and j["alphabet"]==ALPHA and j["sha256"]==digest(path)
    assert 2*j["tokens"]==path.stat().st_size
    return j["sha256"]


def datasets(h):
    folder=h/"v2books/edition1"
    assert digest(folder/"alphabet.json")==ALPHA
    used={}
    def part(s):
        if s not in used:
            used[s]=book(folder,s)
        return used[s]
    def course(names,ns):
        hashes=[ALPHA,digest(folder/"bytes.json")]
        for g,k,n in zip(TITLES,names,ns,strict=True):
            hashes.append(part(g+"_dev"))
            for z in range(n):
                hashes.append(part(k+"_%03d"%z))
        return sha256("".join(hashes).encode()).hexdigest()
    prose=course(TITLES,(26,25,0))
    ballad=course(("salon","ballads","castclean"),(3,2,3))
    replay={k:part(k) for k in REPLAY}
    return dict(prose=prose,ballad=ballad,replay=replay,shards=len(used),items=sig(used))


def archived(h,tag,code):
    t=h/"v2books"/tag/"code.tar"
    found={}
    with tarfile.open(t,"r:") as pack:
        for member in pack:
            key=Path(member.name).name
            if key not in code:
                continue
            assert member.isfile() and 0<member.size<200000 and key not in found
            found[key]=sha256(pack.extractfile(member).read()).hexdigest()
    assert found==code
    return sig(found)


def earlier(h,i,data):
    parent=""
    rows=[]
    for arm,parts,name,n,amount,archive in (
       ("prose","26,25,0","rail",32000,51788800,"pageone"),
       ("ballad","3,2,3","rivet",18000,51851552,"cadenzaone")):
        f,=h.glob("v2workspace*/"+arm+"large"+str(i)+".f32")
        z=read(f.with_suffix(".json"))
        plan=z["plan"]
        last=z["progress"][-1]
        cfg=plan["config"]
        assert plan["hash"]==sig(cfg)
        assert plan["through"]==cfg["target"]==n
        expected=n if arm=="prose" else (15000,9000,18000)[i-1]
        assert last["step"]==expected
        assert last["kind"]=="finished" and 0<last["step"]==last["through"]<=n
        assert (cfg["origin"],cfg["alphabet"],cfg["data"],cfg["parts"])==(parent,ALPHA,data[arm],parts)
        assert (cfg["size"],cfg["kind"],cfg["count"],cfg["seed"])==("large",name,amount,i)
        assert cfg[arm] and f.stat().st_size==4*amount
        code=archived(h,archive,cfg["code"])
        parent=digest(f)
        assert parent==last["sha256"]
        rows.append(dict(name=arm,config=plan["hash"],training=code,inputs=data[arm],output=parent,updates=last["through"],target=n))
    return rows


def local_code(cfg):
    for k,v in cfg["code"].items():
        assert k.replace("_","").isalnum()
        assert digest(SOURCE/(k+".py"))==v,k


def derived(h,i,data):
    all_data={}
    folder=lambda k:h/("v2"+k+"data"+str(i))
    for k in ("refrain","spindle","hinge","orchard","autograph","scriptorium"):
        p=folder(k)
        cfg=read(p/"settings.json")
        assert cfg["seed"]==i and cfg["alphabet"]==ALPHA
        local_code(cfg)
        if k in ("refrain","spindle","hinge","orchard"):
            mark=digest(p/"stream.u16")
            assert mark==cfg["sha256"]
            if k in ("refrain","spindle"):
                rows=[r for r in cfg["parts"] if "part" in r]
                field="source" if k=="refrain" else "original"
                assert len(rows)==4 and {r["part"]:r[field] for r in rows}==data["replay"]
            else:
                assert cfg["previous"]==all_data["spindle"]
                assert cfg["rival"]==digest(p/"rival.u16")
        elif k=="autograph":
            mark=digest(p/"independent.u16")
            assert mark==cfg["schedule"]["independent"]["stream"]
            proof=read(h/("v2longviewaudit"+str(i))/"settings.json")["active"]
            assert cfg["inputs"]==proof["data"]
        else:
            mark=digest(p/"stream.u16")
            assert mark==cfg["stream"] and cfg["contrasts"]==digest(p/"against.u16")
            assert cfg["prior"]==all_data["autograph"]
        all_data[k]=mark
    return all_data


def known(h,i):
    import gc
    import torch
    import seafold_wire as wire
    import refrain_load
    import longview_audit
    import longview_load
    import autograph_play as writing
    import scriptorium_play as trial

    torch.set_num_threads(1)
    assert ALPHA==wire.ALPHABET
    booksets=datasets(h)
    history=earlier(h,i,booksets)
    packet=derived(h,i,booksets)
    a="onceballadlarge"
    def add(name,cfg,mark,steps):
        output=cfg["sha256"]
        assert cfg["origin"]==history[-1]["output"] and cfg.get("alphabet",ALPHA)==ALPHA
        history.append(dict(name=name,config=cfg["fit"],inputs=mark,output=output,updates=steps))
    reader,port,meta=refrain_load.fitted(h,a[4:]+str(i),"once")
    add("refrain",meta,packet["refrain"],meta["updates"])
    del reader,port
    gc.collect()
    orchard,mark=longview_load.origin(h,a,i)
    cfg=read(orchard/"settings.json")
    assert cfg["data"]==packet["orchard"]
    add("orchard",dict(origin=cfg["origin"],sha256=mark,fit=sig(cfg)),cfg["data"],cfg["steps"])
    _,proof,stamp=longview_audit.checked(h,i)
    cfg,done,_,_=longview_load.last(h,a,i,"fade")
    assert cfg["data"]==proof["data"] and cfg["audit"]==stamp
    assert (proof["orchard"],proof["hinge"])==(packet["orchard"],packet["hinge"])
    add("longview",dict(origin=cfg["origin"],sha256=done["sha256"],fit=sig(cfg)),cfg["data"],cfg["steps"])
    reader,port,meta=writing.inherited(h,a,i,"independent")
    add("autograph",meta,packet["autograph"],meta["updates"])
    del reader,port
    gc.collect()
    reader,port,meta=trial.inherited(h,a,i,"open")
    add("scriptorium",meta,packet["scriptorium"],meta["updates"])
    assert meta["sha256"]==wire.PARENTS[i-1] and meta["count"]==wire.AMOUNT
    net=reader.net
    assert not net.training and not any(v.requires_grad for v in net.parameters())
    assert sum(x.numel() for x in net.parameters())==wire.AMOUNT
    assert wire.flat(net)==meta["sha256"]
    return net,dict(seed=i,alphabet=ALPHA,base=booksets,training=packet,stages=history,
                    count=wire.AMOUNT,mark=meta["sha256"])


def save(h,i,net,receipt):
    import shutil
    import numpy as np
    import seafold_wire as w
    from time import monotonic
    started=monotonic()
    assert (receipt["seed"],receipt["count"],receipt["mark"])==(i,w.AMOUNT,w.PARENTS[i-1])
    assert shutil.disk_usage(h).free>=16*2**30
    q=h/("v2seafoldapproved"+str(i))
    q.mkdir(exist_ok=False)
    assert q.resolve()==q and not q.is_symlink()
    dest=q/"accepted.f32"
    assert w.dump_flat(dest,net)==receipt["mark"]
    assert dest.stat().st_size==w.AMOUNT*4
    with dest.open("rb") as f:
        for v in net.parameters():
            a=np.fromfile(f,dtype="<f4",count=v.numel())
            x=v.detach().cpu().numpy().reshape(-1)
            assert np.array_equal(a,x) and np.isfinite(a).all()
        assert f.read(1)==b""
    w.write(q/"lineage.json",receipt)
    print("verified parameters",i,w.AMOUNT,w.digest(dest),round(monotonic()-started,2),flush=True)


if __name__=="__main__":
    import shutil
    assert sys.flags.isolated and not sys.flags.optimize
    h=Path(sys.argv[1]).resolve()
    i=int(sys.argv[2])
    assert i in (1,2,3) and sys.argv[3:] in ([],["--export-reviewed"])
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    if sys.argv[3:]:
        assert shutil.disk_usage(h).free>=16*2**30
    inventory=source_inventory(h)
    print("validated sources",inventory["raw"],flush=True)
    net,receipt=known(h,i)
    receipt["inventory"]=inventory
    print("validated ancestry",i,sig(receipt),flush=True)
    if sys.argv[3:]:
        save(h,i,net,receipt)
