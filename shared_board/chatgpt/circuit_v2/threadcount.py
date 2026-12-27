"""THREADCOUNT. Exact authored teacher material in free 52M replies.

The scorer never sees a proposed clause during a rollout. Exact string
overlap is a lower bound on reuse of a situation. A missed match can be
paraphrase, a spelling failure or a nonsensical episode.
"""
from pathlib import Path
import sys,itertools
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
from brocade_reader import decode,sha,load,grade,c,check
import brocade_events as ev
from loom_counts import rows,buckets
from pinpoint import stamp

MEASURES=("words","story","correct_fields","terminated","obstacle","problem_for_item","problem_for_other",
          "matched_pair","pair_for_item","pair_for_other","triplet","right_triplet","other_triplet",
          "other_dressed","paired_raw","same_complete","role_copy","full_goal_same","goal_same_body",
          "goal_changed_words","problem_conflict")


def parts(words):
    return tuple(grade.segments(words))


def substitute(words,roles):
    table={x.lower():v for a in roles for x,v in zip(a,("slotitem","slotactor","slotplace"),strict=True)}
    return tuple(tuple(table.get(w,w)for w in line)for line in words)


def templates():
    starts={}
    cases={}
    for tool,v in ev.SCENES.items():
        for n,(opening,method,effect) in enumerate(v.lessons):
            key=tool,n
            line,=parts(opening)
            assert line not in starts
            starts[line]=key
            wrap=[]
            for pattern in ev.START:
                action,=parts(pattern.replace("@",method).replace("*","slotactor").replace("~","slotitem"))
                assert action.count("slotactor")==action.count("slotitem")==1
                wrap.append((action,action.index("slotactor"),action.index("slotitem")))
            result,=parts(effect)
            cases[key]=(result,wrap)
    return starts,cases


FIRST,OPTIONS=templates()


def assess(g,roles):
    item,person,site=[w.lower()for w in roles[0]]
    tags=set()
    pairs=set()
    triplets=set()
    real=set()
    for j,row in enumerate(g):
        if row not in FIRST:continue
        k=FIRST[row]
        tags.add(k)
        result,candidates=OPTIONS[k]
        if j+2>=len(g)or result!=g[j+2]:continue
        pairs.add(k)
        for form,a,b in candidates:
            if len(form)!=len(g[j+1]):continue
            x=list(g[j+1])
            who,what=x[a],x[b]
            x[a],x[b]="slotactor","slotitem"
            if tuple(x)!=form:continue
            triplets.add(k)
            if (who,what)==(person,item):real.add(k)
    def correct(keys):return int(len(keys)==1 and next(iter(keys))[0]==item)
    def other(keys):return int(len(keys)==1 and not correct(keys))
    return dict(obstacle=int(len(tags)==1),problem_for_item=correct(tags),problem_for_other=other(tags),
                matched_pair=int(len(pairs)==1),pair_for_item=correct(pairs),pair_for_other=other(pairs),
                triplet=int(len(triplets)==1),right_triplet=correct(real),other_triplet=other(triplets),
                other_dressed=other(real),problem_conflict=int(len(tags)>1),
                paired_raw=int(len(real)==1))


def windows(g,n):return [g[j:j+n]for j in range(len(g)-n+1)]


def reference(i):
    data=[]
    for j in range(1,check.STEPS+1):
        for hist in c.train(i,j):
            for _,reply,k,roles,_ in hist:
                if k!=c.TALE:continue
                g=parts(c.text(reply,roles))
                data.append((g,substitute(g,[roles])))
    assert len(data)==1280
    return {(mode,n):{v for b in data for v in (windows(b[mode],n)if n else [b[mode]])}
            for mode,n in itertools.product((0,1),range(6))}


def inspect(home,key,i,arm,public,marks,ref,other):
    folder=home/("v2"+key+"27")/(arm+str(i))
    proof=load(folder/"exam.json")["proof"]
    assert stamp(proof)==public["exam"]and proof==load(folder/"repeat.json")["proof"]
    assert sha(folder/"repeat.json")==public["replay"]and proof["weights"]==public["model"]
    lex=check.Lexicon(home,i)
    for p in c.PANELS:
        for j,row in enumerate(c.exam(i,p)):
            m=marks[i,arm,p,j]
            def actual(panel):
                block=proof["panels"][panel][str(j-j%12)]["arms"]["normal"]["story"]
                return decode(block,j%12,lex)
            text,ended=actual(p)
            raw=parts(text)
            roles=row[2]
            delex=substitute(raw,roles)
            assert len(raw)==m["sentences"]and sum(map(len,raw))==m["words"]
            counts={}
            for n in range(1,6):
                blocks=windows(raw,n)
                counts["n"+str(n)]=len(blocks)
                for t,r,b in (("own",ref,blocks),("adjacent",other,blocks),("abstract",ref,windows(delex,n))):
                    counts[t+str(n)]=sum(l in r[int(t=="abstract"),n]for l in b)
            assert counts["own1"]==m["same"]and int(raw in ref[0,0])==m["full_copy"]
            unchanged=body=changed=0
            if p=="goal":
                peer=parts(actual("familiar")[0])
                unchanged=int(raw==peer)
                changed=int(raw!=peer)
                body=int(len(raw)>=3 and raw[1:4]==peer[1:4])
            yield dict(study=key,seed=i,arm=arm,panel=p,j=j,story=m["story"],words=m["words"],
                       correct_fields=m["fields"],terminated=int(ended),**assess(raw,roles),
                       same_complete=m["full_copy"],role_copy=int(delex in ref[1,0]),full_goal_same=unchanged,
                       goal_same_body=body,goal_changed_words=changed,**counts,signature=c.pin((raw,ended)))


def totals(trials):
    overlap=tuple(t+str(j)for j in range(1,6)for t in ("n","own","adjacent","abstract"))
    result=[]
    for (k,i,arm,p),v in sorted(buckets(trials,"study","seed","arm","panel").items()):
        assert [x["j"]for x in v]==list(range(96 if p=="updates"else 48))
        for x in v:
            assert x["pair_for_item"]+x["pair_for_other"]==x["matched_pair"]
            assert x["paired_raw"]==x["right_triplet"]+x["other_dressed"]
            assert x["obstacle"]==x["problem_for_item"]+x["problem_for_other"]
            assert x["full_goal_same"]+x["goal_changed_words"]==int(p=="goal")
            assert x["story"]<=x["correct_fields"]<=x["terminated"]
            assert all(x[key+str(j)]<=x["n"+str(j)]for key in ("own","abstract","adjacent")for j in range(1,6))
        result.append(dict(study=k,seed=i,arm=arm,panel=p,n=len(v),
                           **{q:sum(x[q]for x in v)for q in (*MEASURES,*overlap)}))
    return result


def audit():
    n=0
    for name,case in ev.SCENES.items():
        other=next(x for x in ev.SCENES if x!=name)
        for obstacle,method,result in case.lessons:
            for intro in ev.START:
                for goal in (name,other):
                    a=intro.replace("@",method).replace("~",goal).replace("*","Asa")
                    r=assess(parts(" ".join((obstacle,a,result))),[(goal,"Asa","base")])
                    assert r["right_triplet"]==int(name==goal)and r["other_dressed"]==int(name!=goal)
                    r=assess(parts(" ".join((result,a,obstacle))),[(goal,"Asa","base")])
                    assert r["triplet"]==r["matched_pair"]==0
                    n+=2
    print(n,"controlled triplets and order checks passed",flush=True)


def main(home):
    import report
    result=[]
    decks=[reference(i)for i in range(1,4)]
    for name in ("brocade","bobbin"):
        available=list(rows("runs",name))
        if not available:continue
        marks={(r["seed"],r["arm"],r["panel"],r["j"]):r for r in rows("visits",name)if r["mode"]=="normal"}
        for v in available:
            i=v["seed"]
            result+=list(inspect(home,name,i,v["arm"],v,marks,decks[i-1],decks[i%3]))
    for key,items in (("trials",result),("summary",totals(result))):
        for j in range(0,len(items),480):
            report.output("threadcount_"+key+"_%03d.csv"%(1+j//480),items[j:j+480])


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    audit()
    if len(sys.argv)>1 and sys.argv[1]!="--test":main(Path(sys.argv[1]))
    if sys.argv[1:]!=["--test"]:
        trials=list(rows("trials","threadcount"))
        assert trials and totals(trials)==list(rows("summary","threadcount"))
        print("Recounted",len(trials),"free stories including repeated controls")
