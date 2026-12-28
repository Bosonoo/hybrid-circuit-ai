"""CARTPATH. Account every paired branch, including invalid choices and early exits."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cartpath_cases import ARMS,PANELS,pin,check,deck,prefix,words,c,EVENTS,ACTION
from foundry_grade import screen
from brocade_counts import sentences
from switchplate_counts import rows,buckets


def classify(text,z,k,ended,invalid):
    """For the examiner-scaffolded runs, assess only what remains after release."""
    e=z[1][z[3]]
    choices=EVENTS[e]
    score=screen(text,z[6],e)
    rows0=[tuple(w.lower()for w in line)for line in sentences(text)]
    count=0 if k=="free"else 2 if k.startswith("start")else 4
    supplied=[tuple(w.lower()for w in line)for line in sentences(prefix(z,k))]
    assert len(supplied)==count
    ok=rows0[:count]==supplied
    # An extra word appended to a draft without a sentence break counts as a failure too.
    def which(i,options):
        if i<len(rows0):
            for j,ref in enumerate(options):
                if rows0[i]==words(ref):return j
        return -1
    case=which(1,choices.problem)
    tail=which(4,choices.finish)
    early=k.startswith("start")
    action=which(2,[c.text(s,z[6][0])for s in ACTION])
    effect=which(3,[u.result for u in EVENTS])
    want=case if k=="free"else -1 if k=="neutral"else int(k[-1])
    full=bool(ok and len(rows0)==5 and ended and not invalid)
    right=int(full and tail>=0 and tail==want)
    matched=int(full and want>=0 and tail==1-want)
    complete=right
    if k=="free":complete=int(ended and not invalid and score["strict"])
    if early:complete=right*int(action>=0 and e==effect)
    return dict(want=want,problem=case,chosen=tail,proper=int(ok),sentences=len(rows0),done=int(ended),
                invalid=invalid,exact=right,rival=matched,missing=int(tail<0),clean=int(full),
                correct_action=int(action>=0),correct_effect=int(e==effect),complete=complete)


def total(runs,items):
    earlier={r["seed"]:r for r in rows("runs","sparekeylive")}
    old={(r["seed"],r["j"]):r for r in rows("items","sparekeylive")if r["panel"]=="split"}
    parts=buckets(items,"seed")
    panels=[];paired=[];by_goal=[];gates=[];effects=[]
    assert runs and len(parts)==len(runs)
    for rec in runs:
        i=rec["seed"]
        assert rec["model"]==earlier[i]["model"]and rec["source"]==earlier[i]["exam"]and rec["draft"]==check()
        group=parts[i,]
        assert pin(group)==rec["items"]and len(group)==48*8
        identity={}
        for (key,),g in buckets(group,"arm").items():
            assert key in ARMS and len(g)==48
            for j,v in enumerate(g,48):
                z=deck()[j]
                assert v["j"]==j and v["goal"]==z[1][z[3]]
                old0=old[i,j]
                if key=="free":
                    assert v["tape"]==old0["response"]and v["attempt"]==old0["attempt"]
                    # Free completion covers this draft. The older visit also requires
                    # silence before the request. Preserve and verify both measures.
                    assert v["done"]==old0["done"]and v["prefix"]==0
                    assert v["complete"]==v["valid"]*old0["strict"]
                    assert v["complete"]*old0["ready"]==old0["ok"]
                elif key=="neutral":assert v["want"]==-1
                else:assert v["want"]==int(key[-1])
                assert v["attempted"]==v["prefix"]+v["released"]
                assert not (v["exact"]and v["rival"])
                if key.startswith(("close","new","start")):
                    assert v["exact"]==int(v["clean"]and v["want"]==v["chosen"])
                    assert v["complete"]==v["exact"]*(v["correct_action"]*v["correct_effect"]if key.startswith("start")else 1)
                identity[j,key]=v
            panels.append(dict(seed=i,arm=key,n=len(g),**{t:sum(v[t]for v in g)for t in
                ("exact","rival","missing","valid","invalid","correct_action","correct_effect","complete","released")}))
        groups={}
        for key in PANELS:
            result=[]
            for j in range(48,96):
                l,r,t=[identity[j,x]for x in (key+"0",key+"1","neutral")]
                ok=l["complete"]+r["complete"]
                pair=dict(seed=i,part=key,j=j,goal=l["goal"],flip=l["chosen"],flop=r["chosen"],
                     both=int(ok==2),either=int(ok>0),inverse=l["rival"]*r["rival"],
                     same=int(l["chosen"]>=0 and l["chosen"]==r["chosen"]),
                     correct=l["exact"]*r["exact"],either_missing=int(l["missing"]or r["missing"]),
                     same_as_blank=int(t["chosen"]>=0 and l["chosen"]==r["chosen"]==t["chosen"]),
                     changed=int(l["suffix"]!=r["suffix"]))
                paired.append(pair)
                result.append(pair)
            def report(d):
                return {s:sum(v[s]for v in d)for s in
                        ("both","either","inverse","same","correct","either_missing","same_as_blank","changed")}
            groups[key]=report(result)
            by_goal.append(dict(seed=i,part=key,n=len(result),**groups[key]))
            for goal in range(8):
                g=[v for v in result if v["goal"]==goal]
                assert len(g)==6
                effects.append(dict(seed=i,part=key,goal=goal,n=len(g),**report(g)))
        a,b,d=(groups[k]["both"]for k in PANELS)
        gates.append(dict(seed=i,start=a,close=b,novel=d,loss=b-d,assist=b-a,
                    weak=int(b<24),sensitive=int(b>=36 and d>=24)))
    return dict(summary=panels,paired=paired,results=by_goal,effects=effects,gate=gates)


def verify():
    for k,result in total(list(rows("runs","cartpath")),list(rows("items","cartpath"))).items():
        assert result==list(rows(k,"cartpath")),k
        if k=="gate":
            for v in result:print("CARTPATH",v)


if __name__=="__main__":verify()
