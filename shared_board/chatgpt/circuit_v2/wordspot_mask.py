"""WORDSPOT. Verify both replays and mask the required purpose, method and start."""
from pathlib import Path
import sys,json,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import rows,buckets
from promptbook_cases import deck,pin,BRANCH,CUES
from brocade_verify import Lexicon


def get(home):
    data=[q for q in rows("items","wordspotlive")if q["group"]=="change"]
    index=buckets(data,"seed","arm")
    runs=buckets(rows("runs","wordspotlive"),"seed","arm")
    parents=buckets(rows("writers","wordspotlive"),"seed","arm")
    private={}
    joins=[]
    for (i,a),probes in index.items():
        assert len(probes)==48 and len(index)==9
        root=home/"v2wordspot28"/str(i)/a
        assert root.resolve()==root
        author,=parents[i,a]
        rec,=runs[i,a]
        f=root/"repeat.json"
        assert hashlib.sha256(f.read_bytes()).hexdigest()==author["repeat"]
        x,y=[json.loads((root/(p+".json")).read_bytes())for p in ("exam","repeat")]
        r=x["proof"]
        assert pin(r)==x["stamp"]==y["stamp"]==author["exam"]==rec["exam"]and r==y["proof"]
        assert r["seed"]==i and r["arm"]==a and pin(r["events"])==rec["events"]
        lex=Lexicon(home,i)
        for q in probes:
            j,kind=q["j"],q["branch"]
            _,roles,options,_=deck()[j]
            assert kind in ("change0","change1")
            msg,which=options[BRANCH.index(kind)]
            assert pin(msg)==q["cue"]and which==q["target"]
            log=r["events"][str(j-j%12)]["tasks"][kind]["output"]
            raw=[x for x in log["attempt"][j%12]if x!=-1]
            seq=[x for x in log["tape"]["ids"][j%12]if x!=-1]
            assert raw and pin(raw)==q["proposed"]and len(seq)==len(raw)
            assert not any(t<8 for t in seq[:-1])and q["truncated"]==int(seq[-1]!=3)
            seq=seq[:-1]if seq[-1]==3 else seq
            assert pin(seq)==q["story"]
            text=lex.decode(seq)
            stamp=pin(["reader",j,roles,text])
            include=q["facts"]or a=="evidence"
            if include:
                tool,who,where=roles[0]
                order=sorted(range(3),key=lambda k:pin(["series",stamp,k]))
                card=dict(setup=roles[0],options=[CUES[tool][k][0]for k in order],text=text,order=order)
                assert private.setdefault(stamp,card)==card
            joins.append((q,stamp))
    return sorted(private.items()),joins


def letters(home):
    data,joined=get(home)
    sig=pin([(k,q["setup"],q["options"],q["text"])for k,q in data])
    assert len(joined)==432
    return sig,data,joined


def show(home):
    sig,data,_=letters(home)
    print("Reviewed set",sig,len(data))
    for j,(_,q)in enumerate(data,1):
        role="/".join(q["setup"])
        opts="|".join(o.removeprefix("the ")for o in q["options"])
        print(j,role,opts," ".join(q["text"].split()))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    show(Path(sys.argv[1]))
