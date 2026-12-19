"""Recheck private GALLEY and GALLEYR trajectories, then build a self-contained local view.

Use the original data directory. The generated page carries model outputs.
Keep that page and the underlying traces out of source control.
"""
import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from galley_replay import TEMPLATE
from galley_fresh import visits,layout,fingerprint
from galley_cases import histories,grade,condition,mark
from keyway_world import BASE,UPPER,Screen


def digest(data):
    return sha256(data).hexdigest()


def pack(folder,stories,panel,tag):
    proof=json.loads((folder/"score.json").read_bytes())
    assert proof["config"]["exam"]==(fingerprint() if panel=="fresh" else mark())
    assert proof["config"]["run"]==tag
    words=(folder/"actual.private").read_bytes()
    assert digest(words)==proof["texts"]
    rows=[json.loads(line) for line in (folder/"turns.jsonl").read_bytes().splitlines()]
    assert rows==proof["rows"] and len(rows)==48
    blank=np.zeros((6,95,16,8),np.uint8)
    traces=[]
    for pos,(rec,pair) in enumerate(zip(rows,json.loads(words),strict=True)):
        i,j=divmod(pos,2)
        a,b,reply,sent,final=pair
        assert (i,j)==(a,b)==(rec["index"],rec["turn"])
        assert rec["sent"]==digest(sent.encode()) and rec["end"]==digest(final.encode())
        assert rec["expected"]==digest(reply.encode())
        category,_,turns=stories[i]
        assert rec["correct"]==int(grade(category,turns[j][1],sent)["exact"] and rec["exact"])
        scene=(layout if panel=="fresh" else condition)(i,j)
        sim=Screen(blank,scene)
        tape=np.load(folder/f"path_{i:02}_{j}.npy",allow_pickle=False)
        assert tape.shape==(rec["frames"],3) and rec["trace"]==digest(tape.tobytes())
        # Round to the same integer centres as the actual displayed cursor.
        pixels=np.empty((len(tape)+1,3),dtype="<u2")
        def take(t):
            mask=(int(sim.down)+2*int(sim.shift)+4*int(sim.focus)+8*int(sim.done)
                  +16*int(bool(sim.pending))+32*int(bool(sim.dropped)))
            pixels[t]=round(sim.x),round(sim.y),mask+(len(sim.text)<<6)
        take(0)
        lost=-1
        for t,raw in enumerate(tape,1):
            sim.step(raw)
            if sim.dropped and lost<0:
                lost=t
            take(t)
        assert sim.send==sent and sim.text==final and sim.early==rec["premature"]
        assert sim.attempts==rec["attempted"] and sim.applied==rec["applied"]
        assert sim.dropped==rec["dropped"] and bool(rec["submitted"])==sim.done
        assert not rec["exact"] or (sent==reply==final and sim.done)
        traces.append(dict(text=final,keys=sim.drawn,taps=sim.attempts,places=sim.spots,
                           exact=rec["exact"],right=rec["correct"],delay=scene["delay"],drop=scene["drop"],
                           sent=rec["submitted"],failure=rec["failure"],lost=lost,
                           n=len(tape),path=base64.b64encode(pixels.tobytes()).decode("ascii")))
    both=sum(traces[i]["right"] and traces[i+1]["right"] for i in range(0,48,2))
    return dict(results=traces,correct=sum(t["right"] for t in traces),
                exact=sum(t["exact"] for t in traces),complete=both)


def render(root,name):
    assert name in ("rehearsal","recall")
    file=root/"private_readings"/(name+".html")
    file.parent.mkdir(exist_ok=True)
    original=name=="rehearsal"
    stories=list(histories() if original else visits())
    panel="prior" if original else "fresh"
    models=[]
    for i in (1,2,3):
        a=("rivetbase" if original else "drainbase")+str(i)
        b="rivetbase"+str(i)
        base=root/(("v2galley" if original else "v2galleyrfresh")+a)
        second=root/("v2galleyr"+panel+b)
        sides=[pack(base,stories,panel,a),pack(second,stories,panel,b)]
        assert all(l["places"]==r["places"] and l["keys"]==r["keys"]
                   for l,r in zip(sides[0]["results"],sides[1]["results"],strict=True))
        models.append(sides)
    data=json.dumps(dict(sets=models,items=stories,lower=BASE,upper=UPPER),
                    ensure_ascii=True,separators=(",",":"))
    labels=('"5M after practice":"5M before practice"' if original else
            '"5M persistent links":"5M without link persistence"')
    message=("On the left is the original circuit. On the right is the same checkpoint after 1,200 updates on separate examples. Both use the same eyes and hand. " if original else
             "Two matched training histories on different wordings and layouts. On the left new link activity lasts one piece. On the right it persists. These are independently fitted arms. ")
    title="After practice" if original else "What carries over?"
    page=TEMPLATE.replace("Read, choose, type.",title).replace("V2 · Galley","V2 · Galley R")
    page=page.replace("These are the simulator",message+"These are the simulator")
    page=page.replace('"18M circuit":"5M circuit"',labels)
    page=page.replace('visit>=2?', 'tracks[0].drop?')
    assert labels in page and "18M circuit" not in page and "visit>=2?" not in page
    page=page.replace("/*DATA*/",data.replace("<","\\u003c").replace(">","\\u003e").replace("&","\\u0026"))
    if file.exists():
        assert file.read_bytes()==page.encode()
    else:
        with file.open("xb") as fp:
            fp.write(page.encode())
    print(file.name,file.stat().st_size,digest(file.read_bytes()))
    for group in models:
        print([(p["exact"],p["correct"],p["complete"]) for p in group])


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    args=cli.parse_args()
    for version in ("rehearsal","recall"):
        render(args.root,version)
