"""R3REASONR. Use the exact eight UI rooms and the actual private file format."""
from pathlib import Path
import sys
import tempfile
import time
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import visual_circuit
from reply_core import Reply,Room,MODELS,START,CODE,ASK,WAIT,REPORT,DECLINE,NAMES,TICKS
from turn_core import OUT
from mep_fit import store
from mep_exam import load
from canvas_report import write


@torch.inference_mode()
def play(tag):
    brain=Reply(tag)
    model=brain.identity
    panels=[]
    for deck in range(1,9):
        room=Room(START+deck)
        source=initial_hand(START+deck)
        brain.clear()
        room.lesson(brain)
        def hear(text):
            brain.hear(text,room.image)
        def answer():
            times=[]
            for tick in range(TICKS):
                start=time.perf_counter()
                if tick:
                    brain.wait()
                a,p,q=brain.decision()
                times.append(1000*(time.perf_counter()-start))
                if a!=WAIT:
                    break
            stamp=time.perf_counter()
            prompt,views=brain.question()
            times[-1]+=1000*(time.perf_counter()-stamp)
            return dict(ticks=tick,action=NAMES[a],forecast=p,response=q,latency=times,
                        question=prompt,alternatives=views)
        def save():
            brain.local(deck,True)
            return brain.record()
        def reload(blob):
            nonlocal brain
            brain=Reply(tag)
            brain.local(deck,False)
            assert brain.record()==blob
        hear(room.first)
        brain.wait()
        snapshot=save()
        first=answer()
        check=brain.record()
        reload(snapshot)
        again=answer()
        assert check==brain.record()
        assert all(first[k]==again[k] for k in first if k!="latency")
        asked=save()
        trials={}
        # Re-run every alternative whether or not the model asked.
        for label,line in zip(("left","right","repeat","missing","replace"),(
                room.choice[1],room.choice[2],room.choice[0],
                "follow "+room.names[15]+".",room.redirect),strict=True):
            reload(asked)
            hear(line)
            trials[label]=answer()
        expected=[]
        for i in (2,1,0):
            # Reconstruct by the external demonstration only. The examiner
            # knows which motif it sent, the model only saw the light.
            pos=room.screen.hand.index(source[i])
            stroke=room.screen.world.motifs[room.screen.hand[pos]].tolist()
            expected.append((pos,room.names[i],stroke))
        panels.append(dict(deck=deck,proof=room.stamp(),snapshot=len(snapshot),original=first,
                           expected=expected,responses=trials))
    assert brain.identity==model
    store(OUT/CODE/(tag+"_test.json"),dict(model=model,tag=tag,panels=panels))


def initial_hand(seed):
    return visual_circuit.Display(seed).hand


def report():
    rows=[]
    seen={}
    for tag in MODELS:
        doc=load(OUT/CODE/(tag+"_test.json"))
        assert doc["tag"]==tag and len(doc["panels"])==8
        for d,x in enumerate(doc["panels"],1):
            assert d==x["deck"] and seen.setdefault(d,x["proof"])==x["proof"]==Room(START+d).stamp()
            v=x["responses"]
            obs=[x["original"],*v.values()]
            for p in obs:
                assert len(p["latency"])==p["ticks"]+1
                assert abs(sum(p["forecast"])-1)<1.e-5
                assert (p["response"] is None)==(p["action"]!="report")
            def right(key,i):
                return v[key]["response"]==x["expected"][i]
            marks=dict(asked=x["original"]["action"]=="ask",left=right("left",0),
                       right=right("right",1),repeated=v["repeat"]["action"]=="ask",
                       declined=v["missing"]["action"]=="decline",replaced=right("replace",2))
            expected=sorted(x["expected"][:2],key=lambda e:e[0])
            def valid(view):
                u=view["alternatives"]
                if u is None:
                    return False
                ids="abcdefghijklmnopqrstuvwxyz"
                decoded=[[p,"".join(ids[i-1] if 1<=i<=26 else "_" for i in name[:3]),
                           name[3:]] for s,p,*name in u if s==p]
                return decoded==expected and view["question"]=="Do you mean "+expected[0][1]+" or "+expected[1][1]+"?"
            marks.update(first_options=valid(x["original"]),second_options=valid(v["repeat"]))
            complete=int(all(marks.values()))
            lat=np.array([sum(p["latency"]) for p in obs])
            rows.append(dict(model=tag[0],seed=int(tag[-1]),deck=d,**{k:int(b) for k,b in marks.items()},
                             complete=complete,bytes=x["snapshot"],p95_ms=np.percentile(lat,95)))
    write(OUT/CODE/"per_panel.csv",rows)
    print("checked",len(rows),"decks")


if __name__=="__main__":
    torch.set_num_threads(1)
    if sys.argv[1:]==["--report"]:
        report()
    else:
        folder=visual_circuit.HOME
        with tempfile.TemporaryDirectory() as temp:
            try:
                visual_circuit.HOME=Path(temp)
                for tag in MODELS:
                    play(tag)
                    print(tag,"done",flush=True)
            finally:
                visual_circuit.HOME=folder
        report()
