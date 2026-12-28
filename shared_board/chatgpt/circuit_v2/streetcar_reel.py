"""Observe unmodified STREETCAR rollouts. Synthetic input only. No OS hooks."""
from pathlib import Path
import sys,shutil,base64,json,struct,zlib,hashlib,time
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from keyway_world import BLUE,RED
from streetcar_cases import pin,cases
from streetcar_grade import judge,sealed
import broadsheet_world as world
from loom_counts import rows

PLAY=(("split0",0),("split0",1),("split0",2),("split0",3),("return",0),("cancel",0),
      ("earlier",0),("earlier",16),("earlier",17),("earlier",18))
ROOT="v2streetcarview28"
SCREEN=(450,800,3)


def path(h,i):
    d=h/ROOT/str(i)
    assert i in (1,2,3)and d==d.resolve()and not any((v/".git").is_dir()for v in (d,*d.parents))
    return d


def guard(h,start):
    assert time.monotonic()-start<3600 and shutil.disk_usage(h).free>17*2**30
    assert sum(p.stat().st_size for p in (h/ROOT).rglob("*")if p.is_file())<2*2**30


def digest(u):return hashlib.sha256(u).hexdigest()


def read(p):return json.loads(p.read_bytes())


def sha(p):return digest(p.read_bytes())


def chunk(kind,blob):
    return struct.pack(">I",len(blob))+kind+blob+struct.pack(">I",zlib.crc32(kind+blob))


def picture(rgb):
    assert rgb.shape==SCREEN and rgb.dtype==np.uint8
    head=struct.pack(">IIBBBBB",800,450,8,2,0,0,0)
    scan=np.zeros((450,2401),np.uint8)
    scan[:,1:]=rgb.reshape(450,2400)
    code=(b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",head)+chunk(b"IDAT",zlib.compress(scan.tobytes(),5))+chunk(b"IEND",b""))
    return base64.b64encode(code).decode("ascii")


class Recorder:
    def __init__(self):
        self.backgrounds=[]
        self.where={}
        self.film=[]
        self.ref=hashlib.sha256()
        self.previous=False
        self.turn=0
        self.started=[]
        self.scene=None

    def before(self,p,frame,changed):
        assert len(self.film)==p.time and frame.shape==SCREEN
        if p.active and not self.previous:
            self.started.append(p.time)
            self.turn+=1
        self.previous=p.active
        self.ref.update(frame)
        x,y,under=p.sprite
        if changed:
            raw=frame.copy()
            raw[y-4:y+5,x-4:x+5]=under
            key=digest(raw)
            if key not in self.where:
                self.where[key]=len(self.backgrounds)
                self.backgrounds.append(picture(raw))
            self.scene=self.where[key]
        assert self.scene is not None
        assert (x,y)==(round(p.x),round(p.y))
        self.film.append([self.scene,x,y,int(p.down),self.turn if p.active else 0,len(p.text)])

    def after(self,p,a):
        assert p.time==len(self.film)and len(self.film[-1])==6
        self.film[-1].extend([*map(float,a),int(p.edge),int(p.focus),int(p.attempts),int(p.applied),
                              int(p.dropped),int(p.withdrawn),int(p.submit),len(p.text),len(p.pending)])


class Recorded(world.Desk):
    # Exclude the recorder from simulator state, including at a process restart.
    log=None
    def frame(self):
        changed=self.changed
        a=super().frame()
        self.log.before(self,a,changed)
        return a

    def step(self,a):
        super().step(a)
        self.log.after(self,a)


def original(h,i,p,j,cert):
    root=h/"v2streetcar28"/str(i)
    assert root==root.resolve()
    paths=[root/f"{p}_{k}{j}.json"for k in ("exam","repeat")]
    a,b=map(read,paths)
    data=a["proof"]
    assert data==b["proof"]and a["digest"]==b["digest"]==pin(data)
    assert data["identity"]==read(root/"check.json")
    assert data["identity"]["code"]["run"]==sha(Path(__file__).with_name("streetcar_run.py"))
    assert data["task"]==pin(cases(i,p)[j])and data["index"]==j and data["panel"]==p
    assert cert["first"]==sha(paths[0])and cert["repeat"]==sha(paths[1])and cert["data"]==a["digest"]
    return data


def build(h,i,p,j,actor,pixels,book):
    import streetcar_run as s
    import reed_run as live
    sealed_visit=original(h,i,p,j,book[p,j])
    assert sealed_visit["identity"]["code"]==s.code()
    task=cases(i,p)[j]
    saved=s.folder(h,i)/(p+"_restart.npz")if not j else None
    if saved:assert saved.is_file()and saved.resolve()==saved
    movie=Recorder()
    old=live.Desk
    try:
        Recorded.log=movie
        live.Desk=Recorded
        turns=live.roll(actor,pixels,task,saved,True)
    finally:
        live.Desk=old
        Recorded.log=None
    assert turns==sealed_visit["turns"],(p,j)
    assert len(turns)==len(movie.started)==len(task["turns"])
    details=[]
    for k,(r,at)in enumerate(zip(turns,movie.started,strict=True)):
        x=judge(p,task,k,r,sealed_visit["control"][k])
        frames=movie.film[at:at+r["ticks"]]
        assert len(frames)==r["ticks"]and all(v[4]==k+1 for v in frames)
        assert frames[-1][11:17]==[r["press"],r["applied"],r["dropped"],r["withdrawn"],r["submit"],len(r["text"])]
        assert sum(v[9]==1 for v in frames)==r["press"]
        assert sum(v[9]==-1 for v in frames)==r["press"]-(1-r["up"])
        summary={q:r[q]for q in ("action","heard","text","send","ticks","press","applied","dropped","submit","bad",
                                  "wrong","late","issue","up","retries","state","withdrawn","released")}
        summary.update(start=at,passage=sealed(task,p,k,x),phase=task["turns"][k][0],failure=x["failure"],
                       replay=int(bool(r["snapshot"])),matches=int(x["parity"]and x["state"]))
        details.append(summary)
    return dict(panel=p,index=j,receipt=pin(sealed_visit),turns=details,film=movie.film,
           pictures=movie.backgrounds,pixels=movie.ref.hexdigest(),visit=int(all(x["passage"]for x in details)))


def bytes_for(record):
    return json.dumps(record,ensure_ascii=True,separators=(",",":"),allow_nan=False).encode("ascii")


def records(h,i):
    tb=[x for x in rows("times","streetcar")if x["seed"]==i]
    book={(q["panel"],q["j"]):q for q in tb}
    assert len(book)==len(tb)==99
    return book


def run(h,i):
    import streetcar_run as s
    start=time.monotonic()
    d=path(h,i)
    d.mkdir(exist_ok=True,parents=True)
    guard(h,start)
    book=records(h,i)
    actor,rec,pixels,ref=s.load(h,i)
    study,=[r for r in rows("models","streetcar")if r["seed"]==i]
    assert rec["sha"]==study["pack"]and ref==study["atlas"]
    with s.model.routed(actor.author.net,"slow"):
        shots=[]
        for p,j in PLAY:
            data=build(h,i,p,j,actor,pixels,book)
            image=bytes_for(data)
            out=d/f"{p}_{j}.json"
            assert out.resolve()==out
            if not out.exists():
                with out.open("xb")as f:f.write(image)
            assert out.read_bytes()==image
            shots.append(digest(image))
            print("STREETCAR REEL",i,p,j,len(data["film"]),len(data["pictures"]),data["visit"],
                  shots[-1][:14],round(time.monotonic()-start,2),flush=True)
            guard(h,start)
    record=dict(seed=i,source=sha(Path(__file__)),tapes=shots,pack=rec["sha"],order=pin(PLAY))
    assert s.fingerprint(actor.author.net.state_dict())==study["model"]
    cert=d/"program.json"
    assert cert.resolve()==cert
    if not cert.exists():s.save(cert,record)
    assert read(cert)==record


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.no_grad():run(Path(sys.argv[1]),int(sys.argv[2]))
