"""Pack a verified, offline paired replay. No images or key/mouse API in the viewer inputs."""
import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path
import sys
import zlib

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from signpost_world import (FEEDBACK,COUNT,CAP,frame,advance,make,PANEL,stamp)
from signpost_grade import score
from signpost_run import (digest,signature,config,arrange,WAIT,QUIET,TRIALS)
from signpost_train import directory,KINDS


def read(path):
    return json.loads(path.read_bytes())


def replay_trial(path,key):
    """Rebuild every tick from the actual currents, and independently compare the landings."""
    note=read(path/(key+".json"))
    master=read(path/"exam.json")
    assert master["config"]==note["config"]==signature(config(path))
    assert master["trials"][key]==digest(path/(key+".json"))
    assert note["trace"]==digest(path/(key+".npz"))
    with np.load(path/(key+".npz"),allow_pickle=False) as f:
        raw={k:f[k] for k in f.files}
    assert note["evidence"]==stamp(*(raw[k] for k in sorted(raw)))
    summary,results,marks=score(key,note["inputs"],raw)
    x0,items,end,truth,order=make(key if key in PANEL else "single")
    n=len(x0)
    assert n==COUNT*2
    branches=range(2)
    blank=np.zeros(n,bool)
    tape=[]
    # Store the sparse blue channel of each board once. Green always comes
    # from the measured cursor position and applied press level.
    for j in range(len(items)+2):
        final=j>=len(items)
        if final:
            k=j-len(items)
            assert k in branches
            pos=end
            art=arrange(items[0][0],order^k)
            name="again"+str(k)
        else:
            art,pos,y=items[j]
            name="pick"+str(j)
        a=results[name]
        trace=raw[name+"_drive"]
        xy=x0.copy()
        down=blank.copy()
        live=~blank
        first=frame(xy,down,art,pos,live)
        assert stamp(first)==note["inputs"]["cards"][name]["pixels"]
        sparse=[np.flatnonzero(b).tolist() for b in first[...,2]]
        blue=first[...,2].copy()
        motion=[]
        check=[sha256() for _ in range(2)]
        for t in range(CAP+1):
            active=live & (t<CAP)
            img=frame(xy,down,art,pos,active)
            assert np.array_equal(blue*active[:,None,None],img[...,2])
            mot=trace[t]
            obs=np.column_stack((xy,down,active))
            for u in range(2):
                check[u].update(img[u].tobytes())
            # (x,y,down,shown) at observation, then exact three outputs.
            motion.append(np.column_stack((obs,mot)))
            xy,next_level=advance(xy,down,mot)
            live&=~(next_level&~down)
            down=next_level
        assert not down.any() and np.array_equal(xy,raw[name+"_xy"])
        span=0
        fb=np.full(n,-1)
        if not final:
            span=WAIT if key=="delay" else QUIET
            fb=(a["correct"]^(key=="opposite")).astype(int)
            fb[a["hit"]<0]=-1
            if key=="missing":
                fb.fill(-1)
            flash=FEEDBACK[np.maximum(fb,0)].copy()
            flash[fb<0]=0
            assert stamp(flash)==note["inputs"]["cards"][name]["feedback"]["display"]
            x0=xy
            for t in range(span+1):
                img=frame(xy,blank,flash=flash if t==span else None)
                for u in range(2):
                    check[u].update(img[u].tobytes())
        raw_frames=np.stack(motion,1)
        assert np.array_equal(raw_frames[:,:,4:].astype(np.float32),trace.transpose(1,0,2))
        # Pressure and displacement readouts are rounded to four decimals in
        # the exhibit. All drawn positions are integrated before rounding.
        tape.append(dict(name=name,pattern=sparse,wait=span,mark=fb.tolist(),
                         gold=a["target"].tolist(),hit=a["hit"].tolist(),
                         aim=a["choose"].tolist(),valid=a["valid"].astype(int).tolist(),
                         tick=a["first"].tolist(),end=xy.tolist(),check=[h.hexdigest() for h in check],
                         body=raw_frames[:,:,:4].astype(int).tolist(),
                         volts=raw_frames[:,:,4:].round(4).tolist()))
    return dict(tape=tape,total=summary["complete"],opposite=summary["adoption"],
                groups=marks["complete"].astype(int).tolist(),source=note["trace"])


def write(root,dest):
    if dest.exists():
        raise FileExistsError("use a new exhibit path")
    assert dest.suffix==".html"
    bank={}
    for i in (1,2,3):
        for k in KINDS:
            folder=directory(root,k,i)
            for key in TRIALS:
                packet=replay_trial(folder,key)
                bank[k+str(i)+key]=packet
    mark=[]
    for fb in FEEDBACK:
        pix=frame(np.array([[5,6]]),np.zeros(1,bool),flash=fb[None])
        mark.append(np.flatnonzero(pix[0,...,2]).tolist())
    payload=dict(panels=bank,mark=mark,count=COUNT,steps=CAP+1)
    blob=json.dumps(payload,allow_nan=False,separators=(",",":")).encode("ascii")
    pack=base64.b64encode(zlib.compress(blob,5)).decode("ascii")
    pattern=Path(__file__).with_name("signpost_page.html").read_text(encoding="utf8")
    assert pattern.count("__PANELS__")==1
    dest.parent.mkdir(exist_ok=True,parents=True)
    with dest.open("x",encoding="utf8",newline="\n") as f:
        f.write(pattern.replace("__PANELS__",pack))
    print(len(bank),COUNT,len(blob),dest.stat().st_size,digest(dest))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    write(args.root,args.out)
