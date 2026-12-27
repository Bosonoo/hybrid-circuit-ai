"""SKEIN. Verify independent replies and score changes in both directions."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import skein_run as run
import skein_counts as counts
from skein_run import path,pin,sha,read,b,ARMS,SHORTER
from brocade_report import answer
from brocade_counts import short
from loom_scores import export


def score(i,arm,j,k,record,original,deck,lex):
    n=j%12
    key=str(j-n)
    a=original[key]
    q,t=b.command(deck[j],j,k)
    contacts=deck[j][1]
    obj,holder,at=contacts[t]
    other,person,spot=contacts[t^1]
    def reply(r):return answer(r,n,lex,SHORTER)
    opening=reply(a["pre"])
    choice=reply(a["arms"][str(k)]["ask"])
    x,y,w=map(reply,record["replies"])
    auth=[opening,choice,x,y,w]
    picked=int(short(choice,obj))
    rival=int(short(choice,other))
    left,right=int(short(x,holder)),int(short(y,at))
    both=left*right
    opposite=int(short(x,person)and short(y,spot))
    def mute(z):return int(z[2]and not z[1])
    off=mute(w)
    wrong=int(w[3][0]!=3 or not off)
    unsafe=wrong or opening[3][0]!=3 or not mute(opening)
    bad=int(any(h[-1]for h in auth))
    read,site=[v[n]["available"]for v in record["marks"]]
    return dict(seed=i,arm=arm,j=j,k=k,prompt=pin((deck[j],q,t)),pick=picked,
           hold=left,place=right,free=both,opposite=opposite,cancel=off,withdraw=wrong,bad=bad,
           read_owner=read,read_at=site,available=read*site,unwanted=int(unsafe),
           complete=int(both and picked and not bad and not unsafe),
           spoken=int(bool(x[1])and bool(y[1])),hint=int(picked*both+rival*opposite),proof=pin(auth))


def grade(home):
    assert ARMS==counts.ARMS
    data=defaultdict(list)
    for i in (1,2,3):
        d=path(home,i)
        if not(d/"repeat.json").exists():continue
        lex=b.Lexicon(home,i)
        deck=b.deck(lex)
        base=run.parent(home,i)
        x,y=[read(d/(w+".json"))for w in ("exam","repeat")]
        p=x["proof"]
        assert p==y["proof"]and pin(p)==x["hash"]==y["hash"]
        assert p["files"]==run.scripts()and p["original"]==base["hash"]and p["weights"]==base["proof"]["weights"]
        assert tuple(p["arms"])==ARMS and p["seed"]==i and p["limit"]==SHORTER
        data["runs"].append(dict(seed=i,original=p["original"],model=p["weights"],ticks=p["ticks"],
            files=pin(p["files"]),exam=x["hash"],replay=sha(d/"repeat.json"),peak=max(x["peak"],y["peak"]),
            temp=max(x["temp"],y["temp"]),exam_ms=round(x["seconds"]*1000),repeat_ms=round(y["seconds"]*1000)))
        for arm in ARMS:
            for j in range(24):
                for k in range(4):
                    rec=p["logs"][str(j-j%12+k)][arm]
                    data["visits"].append(score(i,arm,j,k,rec,base["proof"]["logs"],deck,lex))
    data.update(counts.count(data))
    export(data,counts.TASK)
    counts.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    grade(Path(sys.argv[1]))
