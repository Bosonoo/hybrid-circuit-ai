"""PLAYHOUSE. Inspect the words freely emitted in PLAYHOUSE. No model, no generation."""
from pathlib import Path
from collections import defaultdict
from functools import lru_cache
import sys,hashlib,json,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
from bookcloth_counts import PIN,rows,buckets,pin,deck
from playhouse_cases import ARMS,ITEMS
from quarry_cases import LESSONS
STUDY="playhouse"
MODES=("both",)
import brocade_counts as g
from brocade_verify import Lexicon


def verify(home,i):
    assert i in (1,2,3)and pin(deck())==PIN
    checked={}
    for a in ARMS:
        writer,=[r for r in rows("writers",STUDY)if r["seed"]==i and r["arm"]==a]
        d=home/"v2playhouse28"/(a+str(i))/"writer"
        x=(d/"exam.json").read_bytes()
        y=(d/"repeat.json").read_bytes()
        assert writer["repeat"]==hashlib.sha256(y).hexdigest()
        p=json.loads(x)["proof"]
        assert p==json.loads(y)["proof"]and writer["exam"]==pin(p)
        assert p["model"]["model"]==writer["model"]and p["deck"]==PIN and p["limit"]==128
        assert (p["seed"],p["arm"])==(i,a)
        checked[a]=p["records"]
    return checked


def lessons(i,lex):
    assert i in (1,2,3)
    yield tuple(sorted((obj,j)for obj in ITEMS for j in range(3)))


@lru_cache(maxsize=12)
def index(k,chosen):
    def single(text):
        seq,=g.segments(text)
        return seq
    return [(obj,j,single(problem),single(action.replace("~",obj)),single(effect))
            for obj,j in chosen for problem,action,effect in (LESSONS[k][obj][j],)]


def overlaps(text,word,k,selected):
    parts=g.segments(text)
    problem=set()
    result=set()
    used=set()
    situation=set()
    mix=set()
    for obj,lid,q,v,e in index(k,selected):
        pre=[j for j,line in enumerate(parts)if line==q]
        after=[j for j,line in enumerate(parts)if line==e]
        loc=[j for j,line in enumerate(parts)if v[0]in line and any(line[p:p+len(v)]==v for p in range(len(line)))]
        if pre:problem.add((obj,lid))
        if after:result.add((obj,lid))
        if loc:used.add((obj,lid))
        if any(first<last for first in pre for last in after):mix.add((obj,lid))
        if any(first<act<last for first in pre for act in loc for last in after):situation.add((obj,lid))
    def right(x):return int(any(w==word for w,j in x))
    def other(x):return int(any(w!=word for w,j in x))
    return dict(problem=right(problem),foreign=other(problem),unmatched=int(not problem),
                action=right(used),effect=right(result),both=right(mix),complete_lesson=right(situation),
                wrong_lesson=other(situation),overlap=pin([sorted(v)for v in (problem,used,result,situation)]))


def placement(text,item,name,other,chosen):
    parts=g.segments(text)
    at=lambda word:next((k+1 for k,line in enumerate(parts)if word.lower()in line),0)
    correct,wrong=at(item),at(other)
    together=[name.lower(),"had","the",item.lower()]
    named=next((k+1 for k,s in enumerate(parts)if list(s)==together),0)
    situations={problem:obj for obj,j,problem,_,_ in index(0,chosen)}
    matches=[(j+1,situations[p])for j,p in enumerate(parts)if p in situations]
    target=matches[0][0]if matches else 0
    return dict(first=correct,rival_at=wrong,intro=int(0<correct<=2),
             wrong_intro=int(0<wrong<=2),account=named,problem_at=target,
             stated=int(bool(correct and correct<target)),fitted=int(bool(target and matches[0][1]==item)))


def mask(home,i):
    raw=verify(home,i)
    lex=Lexicon(home,i)
    chosen=list(lessons(i,lex))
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
                assert catalog.setdefault(key,details)==details
                h=0
                practiced=overlaps(text,item,h,chosen[h])
                fixed=placement(text,item,name,roles[1][0],chosen[0])
                assert grade["normal_form"]==record["normal_form"]
                assert grade["fields"]==record["fields"]
                assert record["limit"]==1-int(ended)
                entries.append(dict(seed=i,arm=a,mode=how,j=j,story=pin(tokens),sample=key,
                    ended=int(ended),restricted=answer["tape"]["bad"][k],familiar=practiced["both"],**fixed,
                    library=pin(chosen[h]),terms=len(chosen[h]),**practiced))
    ordered=sorted(catalog)
    random.Random(6208133+i).shuffle(ordered)
    blind=[catalog[u]for u in ordered]
    assert len(entries)==96
    for r in entries:r["blind"]=ordered.index(r["sample"])+1
    return blind,entries


def prompt(view,start,end):
    print("Reviewed set",pin(view),len(view))
    for j in range(start,min(len(view),end)+1):
        row=view[j-1]
        print(j,"/".join(row["facts"]),"|",row["need"],"|",json.dumps(row["story"],ensure_ascii=True))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    view,records=mask(Path(sys.argv[1]),int(sys.argv[2]))
    if len(sys.argv)>5 and sys.argv[5]=="compact":
        # The eight instructions share the same request for a helpful use of
        # the named object. Use the index to refer to the full prompts.
        from bookcloth_cases import SPEAK
        print("Reviewed set",pin(view),len(view))
        for j in range(int(sys.argv[3]),min(len(view),int(sys.argv[4]))+1):
            row=view[j-1]
            print(j,SPEAK.index(row["need"]),"/".join(row["facts"]),json.dumps(row["story"],ensure_ascii=True))
    elif len(sys.argv)>3:prompt(view,int(sys.argv[3]),int(sys.argv[4]))
    else:print("Masked set",len(view),pin(view))
