"""ERRAND. Inspect the words freely emitted in BOOKCLOTH. No model, no generation."""
from pathlib import Path
from collections import defaultdict
from functools import lru_cache
import sys,hashlib,json,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
from bookcloth_counts import PIN,rows,ARMS,MODES,STUDY,buckets,pin,deck
import brocade_counts as g
from brocade_verify import Lexicon
from brocade_events import SCENES


def verify(home,i):
    assert i in (1,2,3)and pin(deck())==PIN
    checked={}
    for a in ARMS:
        writer,=[r for r in rows("writers",STUDY)if r["seed"]==i and r["arm"]==a]
        d=home/"v2bookcloth27"/str(i)/("writer_"+a)
        x=(d/"exam.json").read_bytes()
        y=(d/"repeat.json").read_bytes()
        assert writer["repeat"]==hashlib.sha256(y).hexdigest()
        p=json.loads(x)["proof"]
        assert p==json.loads(y)["proof"]and writer["exam"]==pin(p)
        assert p["model"]["model"]==writer["model"]and p["deck"]==PIN and p["limit"]==128
        checked[a]=p["records"]
    return checked


def overlaps(text,word):
    parts=g.segments(text)
    problem=set()
    result=set()
    used=set()
    situation=set()
    mix=set()
    for obj,row in SCENES.items():
        for k,(question,action,effect)in enumerate(row.lessons):
            q,=g.segments(question)
            v,=g.segments(action.replace("~",obj))
            e,=g.segments(effect)
            loc=[j for j,line in enumerate(parts)if any(line[p:p+len(v)]==v for p in range(len(line)))]
            pre=[j for j,line in enumerate(parts)if line==q]
            after=[j for j,line in enumerate(parts)if line==e]
            if pre:problem.add((obj,k))
            if after:result.add((obj,k))
            if loc:used.add((obj,k))
            if any(first<last for first in pre for last in after):mix.add((obj,k))
            if any(first<act<last for first in pre for act in loc for last in after):situation.add((obj,k))
    def right(x):return int(any(w==word for w,j in x))
    def other(x):return int(any(w!=word for w,j in x))
    return dict(problem=right(problem),foreign=other(problem),unmatched=int(not problem),
                action=right(used),effect=right(result),both=right(mix),complete_lesson=right(situation),
                wrong_lesson=other(situation),overlap=pin([sorted(v)for v in (problem,used,result,situation)]))


def mask(home,i):
    raw=verify(home,i)
    lex=Lexicon(home,i)
    lookup={(r["arm"],r["mode"],r["j"]):r for r in rows("answers",STUDY)if r["seed"]==i}
    catalog={}
    entries=[]
    for j,(_,q,roles,_)in enumerate(deck()):
        k=j%12
        for a in ARMS:
            for how in MODES:
                answer=raw[a][str(j-k)][how]["branches"]["story"]["log"]
                tape=answer["tape"]["ids"][k]
                spoken=[n for n in tape if n>=0]
                assert tape==spoken+[-1]*(len(tape)-len(spoken))and len(spoken)<=128
                ended=spoken[-1]==3
                tokens=spoken[:-1]if ended else spoken
                assert all(x>=8 and lex.legal[x]for x in tokens)
                text=lex.decode(tokens)
                item,name,place=roles[0]
                record=lookup[a,how,j]
                assert pin(tokens)==record["story_text"]
                grade=g.content(text,roles,False,(set(),set()),ended)
                assert all(grade[h]==record[h]for h in ("actor","object","site","fields","story","outcome"))
                key=pin([q[0],roles[0],text])
                details=dict(need=q[0],facts=[name,item,place],story=text)
                if how=="both":assert catalog.setdefault(key,details)==details
                entries.append(dict(seed=i,arm=a,mode=how,j=j,story=pin(tokens),sample=key,
                    ended=int(ended),restricted=answer["tape"]["bad"][k],**overlaps(text,item)))
    ordered=sorted(catalog)
    random.Random(2286509+i).shuffle(ordered)
    blind=[catalog[u]for u in ordered]
    assert len(entries)==384
    for r in entries:r["blind"]=ordered.index(r["sample"])+1 if r["mode"]=="both"else 0
    return blind,entries


def prompt(view,start,end):
    print("Reviewed set",pin(view),len(view))
    for j in range(start,min(len(view),end)+1):
        row=view[j-1]
        print(j,"/".join(row["facts"]),"|",row["need"],"|",json.dumps(row["story"],ensure_ascii=True))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    view,records=mask(Path(sys.argv[1]),int(sys.argv[2]))
    if len(sys.argv)>3:prompt(view,int(sys.argv[3]),int(sys.argv[4]))
    else:print("Masked set",len(view),pin(view))
