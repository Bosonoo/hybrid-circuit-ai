"""Render an already verified synthetic LOOMDESK task privately. No live input or capture."""
from pathlib import Path
from hashlib import sha256
from base64 import b64encode
from time import monotonic
import sys,struct,json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import loomdesk_run as run
from loomdesk_counts import collect

base=Path(__file__).resolve().parent
encode=lambda b:b64encode(b).decode("ascii")


def turn(actor,s,p,wanted,index,photos,path,pixels):
    line=wanted[1]
    steps=bytearray()
    count=0
    evidence=[]
    seen=set()
    capture=p.frame
    def observe():
        # Reconstruct from the actual cursor and visible echo, no trajectory synthesis.
        nonlocal count
        view=capture()
        flags=sum(int(q)<<k for k,q in enumerate((p.down,p.focus,p.shift,p.done,p.withdrawn,not p.active)))
        xy=round(p.x),round(p.y)
        steps.extend(struct.pack("<HHHHH",*xy,flags,len(p.text),p.attempts))
        if flags not in seen or count%1501==0:
            evidence.append([count,sha256(view.tobytes()).hexdigest()])
            seen.add(flags)
        count+=1
        return view
    # The snapshot saves simulation variables. A local function cannot go in them.
    # Install an observing subclass instead of placing the callable on the instance.
    class Observed(run.Desk):
        def frame(self):
            return observe()
    p.__class__=Observed
    try:
        s,continued,record=run.turn(actor,s,p,path,pixels,False)
        assert continued is p
    finally:p.__class__=run.Desk
    assert count==record["ticks"]
    scene=dict(message=line,answer=p.text,face=p.case["face"],normal=photos[0],upper=photos[1],
               positions=p.spots,keyboard=p.drawn,ticks=count,evidence=evidence,
               stream=encode(steps),title=wanted[0],delay=p.delay,visible=record["action"])
    return s,record,scene


def export(home,i,arm,j):
    from keyway_world import BASE,UPPER
    assert 0<=j<10
    d=run.paths(home,i,arm)
    fit,flags,times=collect(home,i,arm)
    recorded=run.read(d/("exam"+str(j)+".json"))["proof"]
    actor,q=run.load(home,i,arm)
    pixels,h=run.atlas(home)
    assert h==fit["calibration"]and q["hash"]==fit["package"]
    sample=run.worlds.history(i,j)
    expected=[q for q in flags if q["j"]==j]
    assert len(expected)==len(sample["turns"])==len(recorded["turns"])
    pages=[]
    p=None
    s=actor.origin()
    for k,((name,line,case),e,before)in enumerate(zip(sample["turns"],expected,recorded["turns"],strict=True)):
        if p is None:p=run.Desk(pixels,case,line)
        else:
            s=run.gap(actor,s,p)
            p.post(pixels,case,line)
        save=d/"held.npz" if j==0 and name=="story" else None
        s,r,part=turn(actor,s,p,sample["turns"][k],k,(BASE,UPPER),save,pixels)
        assert r==before and part["visible"]==e["action"]
        pages.append(dict(**part,grade=e["failure"],match=e["parity"],press=e["press"],
                          submitted=e["submit"],silent=int(e["nonzero"]==0)))
        print(i,arm,j,k,r["ticks"],r["action"][:14],flush=True)
    data=dict(network=fit["package"],checksum=fit["mark"],seed=i,arm=arm,index=j,
              name=sample["panel"],total=fit["count"],glyphs=encode(pixels[:2].astype(np.uint8).tobytes()),
              display=pages,public_id=times[j]["data"])
    # No user-provided input is accepted. Escape tags even in the authored toy alphabet.
    js=(base/"loomdesk_render.js").read_text(encoding="utf-8")
    html=(base/"loomdesk_view.html").read_text(encoding="utf-8")
    payload=json.dumps(data,sort_keys=True,separators=(",",":"),allow_nan=False).replace("<","\\u003c")
    content=html.replace("<!--TRACE-->",payload).replace("/*RENDER*/",js).encode("utf-8")
    digest=sha256(content).hexdigest()
    path=d/f"visit-{j}-{digest[:12]}.html"
    assert path.resolve()==path
    if not path.exists():
        with path.open("xb")as f:f.write(content)
    assert path.read_bytes()==content
    print("LOOMDESK replay",arm,i,path.name,len(content),digest)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    run.torch.set_num_threads(1)
    run.torch.set_num_interop_threads(1)
    run.torch.use_deterministic_algorithms(True)
    home=Path(sys.argv[1])
    i,a=sys.argv[2].split("/")
    with run.torch.no_grad():
        for j in sys.argv[3:]:export(home,int(i),a,int(j))
