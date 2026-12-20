"""Local read-only player. Re-run instructions on the same pads, verify outcomes."""
from pathlib import Path
import argparse
import json
import re
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from almanac_cases import PANEL,VERBS,TASKS,examples,sign
from almanac_world import Pad
from almanac_run import FAMILIES,ARMS,ACTIONS,load,mark,digest,settings,labels
from keyway_world import atlas
from ribbon_port import SheetAlphabet
from frieze_view import write


def decode(port,row):
    go,n,*tokens=row
    raw=[port.output[t] for t in tokens[:n] if t>=0]
    spoken="".join("".join(chr(int(g)+32) if g<95 else " " for g in x)
                   if x is not None else "[?]" for x in raw)
    return [go,spoken.strip() or "(empty)",int(n>4)]


def rebuild(w,q,t,whole):
    assert mark(w.frame().tobytes())==q["first"] and mark(t.tobytes())==q["sha"]
    moves=[[round(w.x,3),round(w.y,3),0,0]]
    for action in t:
        w.step(action)
        moves.append([round(w.x,3),round(w.y,3),int(w.down),len(w.played)])
    assert mark(w.frame().tobytes())==q["last"] and w.played==q["played"]
    assert [w.attempts,w.missed,int(w.down)]==[q[k] for k in ("attempts","missed","held")]
    whole.append(len(t))
    return dict(keys=[[*xy,VERBS[i]] for xy,i in zip(w.keys,w.layout,strict=True)],
                trace=moves,events=[VERBS[i] for i in w.played],end=q["last"])


def make(root,name,family,seed):
    assert re.fullmatch("[a-z0-9_]+",name)
    target=root/"private_readings"
    target.mkdir(exist_ok=True)
    where=root/("v2almanac"+family+str(seed))
    source=root/("v2almanacfit"+family+str(seed))
    cfg=load(source/"settings.json")
    stamp=digest(where/"settings.json")
    weights={k:digest(source/(k+".f32")) for k in ARMS}
    assert load(where/"settings.json")==dict(settings(cfg,{}),weights=weights)
    bank,_=atlas(root)
    port=SheetAlphabet(root/"v2books/edition1/alphabet.json")
    whole=[]
    model=dict(family=family,seed=seed,panels={},tasks=list(TASKS),tapes={})
    for view in PANEL:
        d=load(where/(view+".json"))
        cases=list(examples(view))
        assert d["run"]==stamp and d["sense"]["course"]==sign(cases)
        results=[]
        expect=labels(cfg["alphabet"],cases).view(48,6,6).tolist()
        for i,case in enumerate(cases):
            row=dict(text=case["account"],questions=case["questions"],read=d["sense"]["reads"][i],
                     expected=[decode(port,q) for q in expect[i]])
            for k in ARMS:
                out=d["receipts"][k]
                preds=out["answer"][i]
                row[k]=dict(spoken=[decode(port,q) for q in preds],correct=[
                    int(a==b and row["read"][0] and row["read"][j+1])
                    for j,(a,b) in enumerate(zip(preds,expect[i],strict=True))])
            results.append(row)
        model["panels"][view]=results
    for k in ARMS:
        block=load(where/("pad_"+k+".json"))
        assert block["run"]==stamp and block["inputs"]==digest(where/"familiar.json")
        file=where/("buttons_"+k+".private")
        assert digest(file)==block["series"]
        buf=np.fromfile(file,dtype="<f4").reshape(-1,3)
        j=0
        clips=[]
        for d in examples("familiar"):
            for cmd in ACTIONS:
                trial=block["rows"][len(clips)]
                assert trial["task"]==cmd and trial["index"]==d["index"]
                w=Pad(bank,d["face"],d["scene"])
                w.show(d["account"])
                w.show(d["questions"][TASKS.index(cmd)])
                n=trial["ticks"]
                clips.append(rebuild(w,trial,buf[j:j+n],whole))
                j+=n
        assert j==len(buf)
        model["tapes"][k]=clips
    assert len(whole)==192
    raw=json.dumps(model,separators=(",",":"),ensure_ascii=True).replace("<",r"\u003c").replace(">",r"\u003e")
    contents=Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    assert contents.count("__PAYLOAD__")==1
    doc=contents.replace("__PAYLOAD__",raw).encode()
    write(target/(name+".html"),doc)
    print(name,family,seed,len(whole),sum(whole),len(doc),mark(doc))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("name")
    cli.add_argument("--family",choices=FAMILIES,default="balladlarge")
    cli.add_argument("--seed",type=int,choices=(1,2,3),default=1)
    make(**vars(cli.parse_args()))
