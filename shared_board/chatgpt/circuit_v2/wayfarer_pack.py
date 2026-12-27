"""WAYFARER. Bounded payload reader adapted from CROSSTOWN. No credentials, service calls, or original datasets.
Return files must be a fixed number of raw finite float32 coefficients and bounded JSON.
Plain data only. All worker torch files stay at their origin.
"""
import ast,hashlib,json,io,math,re,sys,tarfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import seafold_link as sf
import tramline_cases as c

HERE=Path(__file__).resolve().parent
SEALS=("b446c25641979c39c0002f920ad698ec4966544da5fca3b8875189fc59a764be",
       "731b5155a35a1cc929c06715253b8a571a1a4de9b6d206da2fb6f9b1065a2b74",
       "5719ae5bf42392bdb6fc6cadc58cb82b1d753aabd2bcb6a5685ca89fd6300983")
PARENTS=("ff408c5c810c77481daae03eafe5ba7723e891923d12897c8672c1115e6adb83",
         "81978a97a1ef34fcce98eb71a3dd5bd0187bc4382fa0322567ee8b071dcd82d6",
         "ddc6cab4947b65b1386103c4135f5ce7c857773409c90d6cccdb0af7f820f105")
STIMULUS="f46b1463fd2fa608231b17a002a19792de5ca6a75646b82466c47c7ccd6b40ee"
ALLOW=("single","varied","anchor","combined")
SCRIPTS=("grover_cases","tramline_cases","crosstown_core","crosstown_run","crosstown_fit","wayfarer_run","wayfarer_fit","wayfarer_shift")
MODULES=set(SCRIPTS)|set("sys time math pathlib os io json torch hashlib subprocess shutil seafold_wire random quickstep worldschool_balance wayfarer_words".split())
SAVES=(100,4000,8000,16000,24000,32000)
NAMES=("pilot.json","pre.json","fit.json",*(f"step{j}.json"for j in SAVES),"writer.f32")
COUNT=52464160


def check(ok,note):
    if not ok:raise ValueError(note)


def stamp(z):
    return hashlib.sha256(json.dumps(z,sort_keys=True,allow_nan=False).encode()).hexdigest()


def inputs(home,i):
    assert 1<=i<=3
    pack=home/f"v2seafoldcourse{i}.tar"
    seal,weight=SEALS[i-1],PARENTS[i-1]
    check(sf.input_check(pack,seal,weight)==23,"prior archive")
    certified=home/f"v2seafoldapproved{i}"
    ancestry=json.loads((certified/"lineage.json").read_bytes())
    check(ancestry["mark"]==weight==sf.digest(certified/"accepted.f32"),"source lineage")
    check(ancestry["seed"]==i and ancestry["count"]==COUNT,"size")
    check((certified/"accepted.f32").stat().st_size==4*COUNT,"float count")
    return pack


def scripts():
    out={}
    for n in SCRIPTS:
        p=HERE/(n+".py")
        b=p.read_bytes()
        check(p.resolve()==p and b.isascii() and len(b)<24000,"source")
        check(not re.search(rb"(?i)users[\\/]|[A-Za-z]:[\\/]|https?://|[.\w+-]+@[a-z0-9.-]+\.[a-z]+|bearer.\w+|(?:ghp_|hf_|AKIA)\w{15,}",b),"private")
        for node in ast.walk(ast.parse(b)):
            if isinstance(node,ast.ImportFrom):check(node.module.split(".")[0] in MODULES,"module")
            if isinstance(node,ast.Import):check(all(v.name.split(".")[0]in MODULES for v in node.names),"import")
            if isinstance(node,ast.Call)and isinstance(node.func,ast.Name):
                check(node.func.id not in ("exec","eval","__import__","compile"),"dynamic")
        out[p.name]=b
    return out


def make(home):
    import worldschool_balance as b
    ids=b.encoder(home)
    from wayfarer_words import make as batches,audits
    raw=batches(ids)
    check(audits(ids,raw)==STIMULUS,"split")
    check(c.c.seal(raw)==STIMULUS,"lesson")
    src=scripts()
    src["stimulus.json"]=json.dumps(raw,sort_keys=True,separators=(",",":")).encode()
    buf=io.BytesIO()
    with tarfile.open(fileobj=buf,mode="w:",format=tarfile.USTAR_FORMAT)as tar:
        for n,payload in sorted(src.items()):
            info=tarfile.TarInfo(n)
            info.size=len(payload)
            info.mode=0o600
            tar.addfile(info,io.BytesIO(payload))
    check(len(buf.getvalue())<524288,"archive")
    return buf.getvalue()


def safeobj(raw,limit=16*2**20):
    check(0<len(raw)<=limit and raw.isascii(),"receipt")
    def unique(pairs):
        d=dict(pairs)
        check(len(pairs)==len(d),"duplicate field")
        return d
    obj=json.loads(raw,object_pairs_hook=unique)
    stamp(obj)
    return obj


REVIEW=(
 ("aba715dc6ddb086d8b4067d0dded15b0aca29369454f0a7e66f4a71fec98e7aa","b9edea410e6162d775fe75ea7d6ac592bbefef6a8a3cd287a53960ecffca9e47"),
 ("593684279583fef8ee9b9ef47fa3d557f658ca6ac79de6b5cd34b66b29587192","c33909331c338cd7c8dae95cb4b046bc49e4aad4e5ea825b4d50fa2005585f5f"),
 ("37506783c0610f3f3a5fba7caf76d459fb40cc640b9c6ed160488c75af72c31f","78ccddd1dbba9cce72d389eaf5cddb3efba8446cdc6b9b2e14f74d27f0c4acf8"))


def education(v,i,a):
    ids=REVIEW[i-1]
    check(v["review"]=={"aligned":ids[0],"supervision":ids[1]},"material")
    check(v["cool"]==20000 and abs(v["final"]-.000015)<1e-12,"rate")
    check(v["beta"]==(.50 if a in ("anchor","combined")else .05),"weight")
    from wayfarer_shift import schedule
    check(v["center"]==0 and v["plan"]==c.c.seal(schedule(i)),"ordering")
    check(v["forms"]==(24 if a in ("varied","combined")else 1) and v["length"]==14,"wording")
    check(v["center_bytes"]==4*COUNT and v["every"]==2 and v["turns"]==16000,"exposure")
    check(v["review_cases"]==256000 and v["review_labels"]>=256000,"lessons")


def header(raw,i,a):
    doc=safeobj(raw,8000)
    check(set(doc)=={"seed","arm","files","whole","trainer"} and doc["seed"]==i and doc["arm"]==a and a in ALLOW,"type")
    check(doc["trainer"]==sf.digest(HERE/"wayfarer_fit.py"),"trainer")
    check(set(doc["files"])==set(NAMES),"inventory")
    for name,(n,code) in doc["files"].items():
        check(type(n)==int and re.fullmatch("[0-9a-f]{64}",code),"hash")
        check(n==4*COUNT if name=="writer.f32"else 0<n<16*2**20,"length")
    check(doc["whole"]==doc["files"]["writer.f32"][1],"weights")
    return doc


def verify(d,i,a,coefficients=None):
    import numpy as np
    doc=header((d/"return.json").read_bytes(),i,a)
    files=doc["files"]
    data={}
    if coefficients is not None:check(type(coefficients) is bytearray and not coefficients,"private buffer")
    for name,(n,code) in files.items():
        p=d/name
        check(p.resolve()==p.absolute() and p.stat().st_size==n,"returned length")
        if name.endswith(".json"):
            raw=p.read_bytes()
            check(len(raw)==n and hashlib.sha256(raw).hexdigest()==code,"returned hash")
            data[name]=safeobj(raw)
        else:
            h=hashlib.sha256()
            with p.open("rb")as f:
                while chunk:=f.read(4*2**20):
                    h.update(chunk)
                    x=np.frombuffer(chunk,dtype="<f4")
                    check(np.isfinite(x).all()and np.abs(x).max()<10000,"unsafe floats")
                    if coefficients is not None:coefficients.extend(chunk)
            check(h.hexdigest()==code,"returned hash")
    pre,end,pilot=(data[z+".json"]for z in ("pre","fit","pilot"))
    cfg=end["config"]
    check(cfg==pre["config"] and cfg["pilot"]==files["pilot.json"][1] and cfg["trainer"]==doc["trainer"],"pre")
    v=cfg["protocol"]
    check(v==pilot["config"] and v["seed"]==i and v["arm"]==a,"order")
    check(v["size"]==COUNT and v["state"]==28197 and v["course"]==STIMULUS and v["total"]==32000,"dimensions")
    check(v["active"]==COUNT,"trainable")
    check(v["lr"]==.0003 and v["decay"]==[2,2],"loss")
    check(v["initial"]==PARENTS[i-1],"parent")
    check(set(v["scripts"])==set(SCRIPTS) or set(v["scripts"])==set(SCRIPTS)|{"quickstep"},"sources")
    for src,h in v["scripts"].items():check(sf.digest(HERE/(src+".py"))==h,"script")
    education(v,i,a)
    check(pilot["reviews"]==100 and pilot["gradients"]["auxiliary"]["count"]>=16,"rehearsal")
    for doc0 in (pilot,pre,end):
        check(0<doc0["peak"]<=13*2**29 and 0<doc0["maximum"]<86,"safety")
    for row in end["curve"]:
        j=row["step"]
        eta=.0003*(.05+.95*.5*(1+math.cos(math.pi*max(0.,(j-20000)/12000))))
        if j>0:
            check(row["reviews"]==j//2-(j-25)//2 and row["prior"]>=0,"lessons")
            check(abs(row["eta"]-eta)<1e-12,"schedule")
    check([r["lesson"]for r in pre["tape"]]==[-1,50,-1,51,-1,52,-1,53,-1,54],"resume across rehearsal")
    check([q["wording"] for q in pre["tape"]]==list(range(4,14)),"review parity")
    check(len({q["request"]for q in pre["tape"]})==(1 if v["forms"]==1 else 10),"request map")
    check(pilot["graph"] and pilot["steps"]==200 and pilot["permit"] and len(pilot["gradients"]["grad"])>0,"pilot")
    check([q["step"]for q in end["curve"]]==list(range(0,32001,25)),"curve")
    check(pre["curve"]==end["curve"][:5] and end["tape"]==pre["tape"] and len(pre["tape"])==10,"restart")
    check([q["step"]for q in end["tape"]]==list(range(101,111))and end["end"]==32000,"updates")
    for mark in SAVES:
        z=data[f"step{mark}.json"]
        check(z["spec"]==stamp(cfg) and z["curve"]==stamp(end["curve"][:1+mark//25]),"snapshot")
        check(z["tape"]==stamp(end["tape"]if mark>100 else []),"tape")
    check(doc["whole"]==end["whole"]==z["full"],"recovered")
    return doc
