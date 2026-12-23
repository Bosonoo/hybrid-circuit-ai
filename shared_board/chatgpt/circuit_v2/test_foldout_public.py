"""Confirm the FOLDOUT arithmetic and criteria independently of rendering."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_stagecraft_public import index
KEYS=("seed","face","mode","form")


def recount():
    assert not sys.flags.optimize
    meta=index("foldout","runs",KEYS[:2])
    scores=index("foldout","inputs",KEYS)
    worlds=index("foldout","worlds",(*KEYS,"j","q"))
    assert meta and len(scores)==16*len(meta)and len(worlds)==768*len(meta)
    by=defaultdict(list)
    for k,r in worlds.items():
        v=int(r["distinct"])
        tool,job=int(r["tool"]),int(r["job"])
        assert 1<=v<=4 and tool in range(3)and job in range(3)
        assert (v==1)==(tool+job==0)
        if v==4:assert tool==job==2
        assert int(k[-1]) in range(4)and int(k[-2])in range(24)
        by[k[:4]].append(v)
    controls=set()
    for (seed,f),z in sorted(meta.items()):
        assert int(seed)in (1,2,3) and int(f)in range(6)
        controls.add((z["atlas"],z["light"],z["code"],z["lens"],z["tokenizer"]))
        assert z["card"]!=z["shuffled"] and int(z["n"])==867
        for name in ("tail","wide","card","shuffled"):
            pieces=flawless=packets=lost=0
            for task,n in (("common",384),("novel",384),("retained",96),("later",3)):
                x=(seed,f,name,task)
                r=scores[x]
                assert int(r["n"])==n
                v=by[x]
                assert len(v)==int(r["quartets"])==(96 if n==384 else 0)
                assert v.count(1)==int(r["merged"])and v.count(4)==int(r["distinct"])
                assert 0<=int(r["characters"])<=int(r["displayed"])<=int(r["total"])
                assert 0<=int(r["exact"])<=int(r["pieces"])<=n
                if name!="tail":
                    assert n==int(r["tested"]) and r["displayed"]==r["total"]
                else:assert int(r["tested"])==0
                pieces+=int(r["pieces"])
                lost+=sum(int(r[k])for k in ("unsigned","row","crop"))
                flawless+=int(r["unaffected"])
                packets+=int(r["distinct"])
            if pieces==flawless==867 and lost==0 and packets==192:
                print("decoded criteria",seed,f,name)
    assert len(controls)==1
    print("Verified",len(meta),"reversed replays and",len(worlds),"paired groups")


if __name__=="__main__"and "--public"in sys.argv:recount()
