"""STORYPORT. An audited, deterministic supplemental package for numerical study.

The previously certified base export stays unchanged. Pack only synthetic integer
practice arrays and reviewed scripts. Never accept executable files from a worker.
"""
from pathlib import Path
import ast,gzip,hashlib,io,json,math,re,sys,tarfile
sys.path.insert(0,str(Path(__file__).resolve().parent))
from homeroom_pack import safeobj,inputs,check,stamp,HERE,sf,PARENTS,COUNT
import storyport_pins as approved


ALLOW=("fixed","varied","whole","short","emphasis")
PARTS=("briar","fixed","varied")
NAMES=("pilot.json","pre.json","step100.json","fit.json","writer.f32")
SHORT=("x","y","e","sizes","marks","receipt")
STUB=b'"""Numerical constants only. Never supply a reference answer."""\nclass c:\n    STEPS=1024\n    WIDTH=1024\n'
MODULES=set("sys time math os io torch hashlib pathlib sys ctypes json shutil subprocess numpy seafold_wire seafold_trial storyport_scan briar_deck briar_core book_scan".split())
CODE=("storyport_run","storyport_scan","briar_core")


def field(file,key):
    rows=ast.parse((HERE/file).read_bytes()).body
    v,=[x.value for x in rows if isinstance(x,ast.Assign) and len(x.targets)==1 and
        getattr(x.targets[0],"id",None)==key]
    return ast.literal_eval(v)


def pins():
    return dict(briar=field('briar_core.py','PLANS'),**field('tinker_train.py','PINS'))


def scripts():
    out={"briar_deck.py":STUB}
    for n in CODE:
        p=HERE/(n+".py")
        b=p.read_bytes()
        check(p.resolve()==p and b.isascii()and len(b)<24000,"script")
        check(not re.search(rb"(?i)users[\\/]|[A-Za-z]:[\\/]|https?://|[.\w+-]+@[a-z0-9.-]+\.[a-z]+|bearer.\w+|(?:ghp_|hf_|AKIA)\w{15,}",b),"private")
        for node in ast.walk(ast.parse(b)):
            if isinstance(node,ast.ImportFrom):
                check(node.module.split(".")[0] in MODULES,"module")
                if node.module=="briar_deck":check([v.name for v in node.names]==["c"],"dimensions")
            if isinstance(node,ast.Import):check(all(v.name.split(".")[0]in MODULES for v in node.names),"import")
            if isinstance(node,ast.Call)and isinstance(node.func,ast.Name):
                check(node.func.id not in ("exec","eval","__import__","compile"),"dynamic")
        out[p.name]=b
    return out


def check_deck(meta,i,kind):
    assert i in (1,2,3)and kind in PARTS and set(meta)==set(SHORT)
    assert all(re.fullmatch("[0-9a-f]{64}",meta[f])for f in ("x","y","e","receipt"))
    assert len(meta["sizes"])==4 and all(type(n)is int and 0<n<1024**2 for n in meta["sizes"])
    assert type(meta["marks"]) is int and 0<meta["marks"]<=sum(meta["sizes"][:2])
    assert pins()[kind][i-1]==meta['receipt']
    assert stamp(meta)==approved.DECK[i-1][PARTS.index(kind)]


def make(h,i):
    import briar_deck as b, tinker_deck as t
    assert b.c.WIDTH==b.c.STEPS==1024 and t.c.STEPS==1024
    info=dict(seed=i,lessons={})
    out=scripts()
    same=None
    for a in PARTS:
        doc,x,y,e=b.build(h,i)if a=="briar"else t.build(h,i,a)
        assert doc['seed']==i and doc["across"]==2048 and not doc["twice"]
        deck={n:doc[n]for n in SHORT if n!="receipt"}
        deck["receipt"]=b.b.seal(doc)
        check_deck(deck,i,a)
        info['lessons'][a]=deck
        older=[]
        for n,v in zip("xye",(x,y,e),strict=True):
            raw=v.tobytes()
            assert v.shape==(1024,4,1024) and v.dtype.str=="<i2"
            assert hashlib.sha256(raw).hexdigest()==deck[n]
            older.append(hashlib.sha256(v[:,3].tobytes()).hexdigest())
            out[f"{a}_{n}.i16"]=raw
        if same is None:same=older
        assert same==older
        del x,y,e,v,raw
    out['lessons.json']=json.dumps(info,sort_keys=True,separators=(",",":")).encode()
    buf=io.BytesIO()
    with gzip.GzipFile(fileobj=buf,mode="wb",mtime=0,compresslevel=3)as gz,tarfile.open(
            fileobj=gz,mode="w|",format=tarfile.USTAR_FORMAT)as archive:
        for name,raw in sorted(out.items()):
            entry=tarfile.TarInfo(name)
            entry.size=len(raw)
            entry.mode=0o600
            archive.addfile(entry,io.BytesIO(raw))
    data=buf.getvalue()
    verify_input(data,i)
    return data


def verify_input(data,i):
    assert 0<len(data)<15*2**20 and i in (1,2,3)
    files=scripts()
    expected={"lessons.json":8096,**{n:24000 for n in files},
              **{f"{z}_{field}.i16":8*2**20 for z in PARTS for field in "xye"}}
    digests={}
    with tarfile.open(fileobj=io.BytesIO(data),mode="r|gz")as a:
        for v in a:
            key=v.name
            assert key in expected and 0<v.size<=expected.pop(key)and v.isfile()
            assert v.mode==0o600 and not(v.mtime or v.uid or v.gid or v.gname or v.uname or v.pax_headers)
            raw=a.extractfile(v).read()
            assert len(raw)==v.size
            if key in files:assert raw==files[key]
            elif key=="lessons.json":info=safeobj(raw,8096)
            else:
                assert v.size==8*2**20
                digests[key]=hashlib.sha256(raw).hexdigest()
    assert not expected and set(info)=={"seed","lessons"}and info["seed"]==i
    assert set(info["lessons"])==set(PARTS)
    for kind,meta in info["lessons"].items():
        check_deck(meta,i,kind)
        for field in "xye":assert digests[f"{kind}_{field}.i16"]==meta[field]
    assert stamp(info)==approved.LESSONS[i-1]
    return info


def approved_input(data,i):
    assert type(i)is int and 1<=i<=3
    assert hashlib.sha256(data).hexdigest()==approved.ZIP[i-1]
    return verify_input(data,i)


def header(raw,i,a):
    doc=safeobj(raw,8000)
    check(set(doc)=={"seed","arm","files","whole","trainer"}and doc["seed"]==i and
          doc["arm"]==a and a in ALLOW,"return")
    check(doc["trainer"]==sf.digest(HERE/"storyport_run.py"),"unknown trainer")
    check(set(doc["files"])==set(NAMES),"extra file")
    for n,(size,code)in doc["files"].items():
        check(type(size)is int and re.fullmatch("[a-f0-9]{64}",code),"file hash")
        check(size==4*COUNT if n=="writer.f32"else 0<size<2**20,"file length")
    check(doc["whole"]==doc["files"]["writer.f32"][1],"parameter digest")
    return doc


def fade(j):
    p=max(j-50,0)/(1024-50)
    return .0003*min(j/50,1.)*(.1+.45*(1.+math.cos(math.pi*p)))


def records(vals,i,a,whole):
    pre,end,snap,pilot=(vals[k+".json"]for k in ("pre","fit","step100","pilot"))
    cfg=end["spec"]
    assert cfg==pilot["spec"]==pre["spec"] and pilot["permit"]is True
    assert 0<pilot["projection"]<1600 and 0<pilot['seconds']<pilot["elapsed"]
    kind=a if a in ("fixed","varied")else "briar"
    check_deck(cfg["deck"],i,kind)
    assert cfg['model']==approved.MODEL and cfg['schedule']=='cosine50'
    assert cfg["count"]==COUNT and cfg["start"]==PARENTS[i-1]and cfg["seed"]==i and cfg["arm"]==a
    assert cfg["scope"]==("whole"if kind!="briar"else a)
    assert cfg["state"]==28197 and cfg["faster"]==4524288 and cfg["steps"]==1024 and cfg["first"]==100
    assert cfg["horizon"]==(256 if a=="short"else 1024) and cfg["action"]==(4 if a=="emphasis"else 1)
    assert cfg["shares"]==[.5,.25,.25]and cfg["width"]==1024 and cfg["chunk"]==256 and cfg['groups']==4
    assert cfg['end']==fade(1024)and cfg["rate"]==.0003 and cfg["lower"]==.1
    assert cfg["optimizer"]=="Adam"and cfg["clip"]==1 and cfg["bits"]=="bf16"
    assert cfg["programs"]=={n[:-3]:hashlib.sha256(data).hexdigest()for n,data in scripts().items()}
    assert end["combined"]==whole and snap["spec"]==stamp(cfg)and snap["at"]==100
    assert pre["history"]==end["history"][:110]and pilot["history"]==end["history"][:200]
    assert snap["history"]==stamp(end["history"][:100])and snap["proof"]==end["history"][99]["proof"]
    assert snap["durations"]==stamp(end["durations"][:100])and end["durations"][:100]==pre["durations"][:100]
    assert all(re.fullmatch("[a-f0-9]{64}",snap[t])for t in ("live","file","params","proof"))
    for v,first,last in ((pilot,0,200),(pre,0,110),(end,100,1024)):
        assert v["start"]==first and v["end"]==last and v["restored"]==(10 if first else 0)
        assert len(v["history"])==len(v["durations"])==last and all(q>0 for q in v["durations"])
        assert v["control"]["eligible"]==COUNT and v["control"]["parity"]==1
        assert 0<v["maximum"]<86 and 0<v["peak"]<=13*2**29
        ad=v["earlier"]
        assert ad['whole']['count']>0 and ad['short']['count']==ad['reset']['count']==0
        assert ad["whole"]["signal"]==ad["short"]["signal"]and ad["whole"]["loss"]==ad["short"]["loss"]
        assert v["changes"]["earlier"]>0 and v["changes"]["plain"]>0
    for j,z in enumerate(end["history"],1):
        assert z["step"]==j and abs(z["lr"]-fade(j))<1e-15 and z["lower"]==.1*z["lr"]
        assert min(z["norm"],z["loss"],*z["source"])>=0 and len(z["source"])==4
        if j==1 or 100<=j<=110 or j==1024:assert re.fullmatch('[a-f0-9]{64}',z['proof'])


def verify(d,i,a,coefficients=None):
    import numpy as np
    doc=header((d/"return.json").read_bytes(),i,a)
    vals={}
    if coefficients is not None:assert type(coefficients)is bytearray and not coefficients
    for n,(size,code)in doc["files"].items():
        p=d/n
        assert p.resolve()==p.absolute() and p.stat().st_size==size
        if n.endswith('.json'):
            raw=p.read_bytes()
            assert len(raw)==size and hashlib.sha256(raw).hexdigest()==code
            vals[n]=safeobj(raw,2**20)
        else:
            h=hashlib.sha256()
            with p.open("rb")as f:
                while block:=f.read(4<<20):
                    h.update(block)
                    arr=np.frombuffer(block,dtype="<f4")
                    assert np.isfinite(arr).all()and np.abs(arr).max()<10000
                    if coefficients is not None:coefficients.extend(block)
            assert h.hexdigest()==code
    records(vals,i,a,doc["whole"])
    return doc


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize and len(sys.argv)==4
    src,output=map(Path,sys.argv[1:3])
    assert not any((p/".git").exists()for f in (src,output)for p in (f,*f.parents))
    n=int(sys.argv[3])
    inputs(src,n)
    data=make(src,n)
    with output.open('xb')as f:f.write(data)
    assert output.read_bytes()==data
    print("STORYPORT",n,len(data),sf.digest(output),stamp(verify_input(data,n)),flush=True)
