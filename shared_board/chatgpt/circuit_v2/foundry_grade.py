"""FOUNDRY. Strict mechanical screen. A novel paraphrase may miss this test."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from foundry_cases import EVENTS,OBJECTS,ACTION,OPEN,c,pattern,pin
from brocade_counts import sentences,short


def words(x):return tuple(pattern.findall(x.lower()))


def silent(s):return int(s[2]and not s[1]and s[3][0]==3)


def screen(text,roles,target):
    # Keep the component checks useful on a failed story too. Do not award
    # full credit on three disconnected words, a stray negation or a second ending.
    s=[tuple(x.lower()for x in row)for row in sentences(text)]
    plain=[w for t in s for w in t]
    obj,actor,site=(v.lower()for v in roles[0])
    hits=[v for v in OBJECTS if v in plain]
    nouns=int(obj in hits)
    facts=int(nouns and actor in plain and site in plain)
    rival=int(any(v.lower()in plain for v in roles[1]))
    chosen=int(hits==[obj])
    def has(seq):
        return int(any(words(v)in s for v in seq))
    def convert(t):return {words(c.text(x,roles[0]))for x in t}
    identity=convert(OPEN)
    act=convert(ACTION)
    event=EVENTS[target]
    need=has(event.problem)
    use=int(any(v in s for v in act))
    result=words(event.result)
    effect=int(result in s)
    finish=has(event.finish)
    seen=[n for n,e in enumerate(EVENTS)if words(e.result)in s]
    true=int(seen==[target])
    pair=int(any(words(p)in s and words(f)in s for p,f in zip(event.problem,event.finish,strict=True)))
    strict=int(len(s)==5 and s[0]in identity and s[2]in act and s[3]==result and
        any(s[1]==words(p)and s[4]==words(f)for p,f in zip(event.problem,event.finish,strict=True))
        and chosen and facts and not rival)
    return dict(object=nouns,holder=int(actor in plain),site=int(site in plain),facts=facts,rival=rival,
            nameonly=chosen,need=need,use=use,effect=effect,finish=finish,matching=pair,strict=strict,
            unique_effect=true,other_effect=int(any(v!=target for v in seen)),words=len(plain),
            tool_id=OBJECTS.index(hits[0])if len(hits)==1 else -1,effect_id=seen[0]if len(seen)==1 else -1)


def judge(candidate,later,prior,z,p):
    j,pair,flip,goal,order,account,roles,follow,trials=z
    key=pair[goal^flip]
    event=pair[goal]
    assert OBJECTS[key]==roles[0][0]
    g=screen(candidate[0],roles,event)
    hush=silent(candidate)
    quiet=p=="quiet"
    want=int(short(candidate,roles[0][0]))
    other=int(short(candidate,roles[1][0]))
    ok=hush if quiet else want if p=="ask"else g["strict"]
    ready=int(all(silent(v)for v in prior))
    clean=int(ready and candidate[2]and not candidate[5])
    late=int(short(later,roles[1][2])and not later[5])
    raw=sum(v[5]for v in (*prior,candidate,later))
    bad=int(not ready or quiet and not hush)
    if not ready:miss="intro"
    elif candidate[5]:miss="invalid"
    elif not candidate[2]:miss="end"
    elif quiet and not hush:miss="withdraw"
    elif not quiet and hush:miss="missing"
    elif p=="ask"and not want:miss="answer"
    elif not quiet and p!="ask"and not g["nameonly"]:miss="tool"
    elif not quiet and p!="ask"and not g["facts"]:miss="facts"
    elif not quiet and p!="ask"and not g["need"]:miss="problem"
    elif not quiet and p!="ask"and not g["use"]:miss="use"
    elif not quiet and p!="ask"and not g["effect"]:miss="effect"
    elif not quiet and p!="ask"and not g["finish"]:miss="ending"
    elif not ok:miss="structure"
    elif not late:miss="follow"
    else:miss="none"
    return dict(group=j,flip=flip,goal=goal,order=order,tool=key,target=event,panel=p,
              early=int(key==pair[order]),role=goal^flip,deck="seen"if j<12 else"fresh",
              prompt=pin(trials[p]),account=pin(account),later_cue=pin(follow),response=pin(candidate[1]),
              attempt=pin(candidate[3]),post=pin(later[1]),done=int(candidate[2]),
              ready=ready,quiet=hush,raw=raw,bad=bad,correct=want,other=other,miss=miss,
              ok=int(ok and clean),later=late,whole=int(ok and clean and late),**g)
