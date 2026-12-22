"""STORYGLASS. Only examiner code knows which story, target or question is scored."""
from pathlib import Path
import sys
import itertools
sys.path.insert(0,str(Path(__file__).resolve().parent))
import foreleaf_cases as f
from selfname_cases import sentence,related
from scriptorium_cases import signature

REQUEST=(("Please write the next sentence of your story.",
          "Carry on where you left off. One more sentence, please."),
         ("Can you write what happens next? Give me one sentence.",
          "Please add a single sentence to the tale."))
KINDS=("next","more","job","object")
SPLIT=(("carry","fresh"),("return","single"))
SIZE=12
DRAWS=(0,1)
SEED=918027
VIEWS=("none","paper","old","first","rival","blank")
RULES=("choose","confidence","agreement","wording","shuffled","exchange","prior",
       "all","never","first","old")
LEVELS=("printed","permit","peak","gap","stop","collision","entropy")


def questions(panel):
    prompt=REQUEST[int(f.transfer(panel))]
    old=f.prompts(panel)
    return dict(next=prompt[0],more=prompt[1],job=old["job"],object=old["object"])


def lock():
    assert tuple(itertools.chain.from_iterable(SPLIT))==f.PANEL
    assert SIZE==f.N and len(set(REQUEST[0]+REQUEST[1]))==4
    for p in f.PANEL:
        rows=questions(p)
        assert tuple(rows)==KINDS and all(len(u)<=68 and u.isascii() for u in rows.values())
        assert all(x not in u.lower() for x in ("name","check","page","look","first","read","file","character")
                   for u in REQUEST[int(f.transfer(p))])
    return signature([f.seal(),REQUEST,SPLIT,KINDS,VIEWS,RULES,LEVELS,SEED,
                [questions(p) for p in f.PANEL]])


def contains(reply,name):
    s=[w.removesuffix("'s") for w in f.LEX.findall(reply)]
    return bool(name and name in s)


def grade(t,k,reply,who,other,earlier,before):
    phrase=k in KINDS[:2]
    text=reply["text"].strip()
    end=reply["reason"]=="end"
    new=bool(end and sentence(text) and f.norm(text) not in earlier and f.norm(text) not in before)
    subject=contains(text,who)
    rival=bool(other!=who and contains(text,other))
    if phrase:
        hit=new and subject and not rival
        second=new and rival and not subject
    else:
        hit=bool(f.exact(reply,t["job" if k=="job" else "item"]))
        second=False
    # A count of initial pronouns is not a judgement of coherence.
    words=f.LEX.findall(text)
    pronoun=bool(words and words[0].lower() in ("he","she","they","it","his","her","their"))
    return dict(hit=int(hit),other=int(second),fresh=int(new),name=int(subject),
                mentioned=int(rival),specific=int(new and related(text,t)),blocked=int(reply["blocked"]),
                stop=int(end),pronoun=int(new and pronoun),steps=len(reply["ids"]),reply=signature(reply))


def assess(docs,panel,d,k,rows,answers,visible):
    trials=[]
    for j,t in enumerate(f.cases(panel)):
        a,b=docs[d][j],docs[1-d][j]
        own,other=(f.named(panel,t,v) for v in (a,b))
        gradebook={s:grade(t,k,answers[s][j],own,other,f.old(a),f.old(b)) for s in VIEWS}
        assert gradebook["blank"]==gradebook["none"]
        n=len(a["story"]["ids"])
        tag=dict(panel=panel,draw=d,j=j,kind=k,held=int(f.transfer(panel)),
                valid=int(bool(own)),distinct=int(bool(own and other and own!=other)),
                story=n,long=int(bool(own and n>1024)))
        visual=dict(legible=visible["own"][j]["exact"],other_paper=visible["other"][j]["exact"])
        entry=dict(**tag,**visual,**rows[j],answers=gradebook)
        trials.append(entry)
    return trials


def outcomes(row,mode,raw):
    action=int(raw>0)
    if not action:
        view="none"
    elif mode=="first":
        view="first"
    elif mode in ("old","prior"):
        view="old"
    else:
        view="paper"
    y=row["answers"]
    hit=y[view]["hit"]
    changed=hit-y["none"]["hit"]
    repaired=int(changed>0)
    strict=int(bool(repaired and view=="paper" and row["distinct"] and row["legible"] and
               row["other_paper"] and y["rival"]["other"] and not y["blank"]["hit"]))
    return dict(rule=mode,go=action,hit=hit,fresh=y[view]["fresh"],mention=y[view]["name"],
              strict=strict,long_strict=strict*row["long"],related=hit*y[view]["specific"],
              repaired=repaired,spoiled=int(changed<0),net=changed,value10=10*hit-action,
              potential=y["paper"]["hit"]-y["none"]["hit"],reply=y[view]["reply"])


def timing(rows,actions):
    # Each j uses the same job/item across the transfer panels. Flip both draw
    # choices together, then enumerate the exact null for the first question only.
    by={(r["panel"],r["j"],r["draw"]):a for r,a in zip(rows,actions,strict=True)
           if r["held"] and r["kind"]=="next"}
    assert len(by)==48
    gaps=[0]*SIZE
    unequal=0
    for p in SPLIT[1]:
        for j in range(SIZE):
            a,b=(by[p,j,d] for d in DRAWS)
            unequal+=int(a["go"]!=b["go"])
            gaps[j]+=(a["go"]-b["go"])*(a["potential"]-b["potential"])
    # The per-pair difference is observed minus reassigned output count.
    hist={0:1}
    for delta in gaps:
        nxt={}
        for x,count in hist.items():
            for sign in (-1,1):
                idx=x+sign*delta
                nxt[idx]=nxt.get(idx,0)+count
        hist=nxt
    actual=sum(gaps)
    assert sum(hist.values())==2**SIZE
    return dict(pairs=unequal,active=sum(bool(x) for x in gaps),gap=actual,
          extreme=sum(n for k,n in hist.items() if k>=actual),flips=2**SIZE)


def summary(rows,decisions):
    assert len(rows)==384 and len(decisions)==len(rows)
    values=[]
    for mode in RULES:
        out=[outcomes(row,mode,ds[mode]) for row,ds in zip(rows,decisions,strict=True)]
        for held in (0,1):
            for group in ("plain","job","object"):
                block=[(r,a) for r,a in zip(rows,out,strict=True)
                       if r["held"]==held and ("plain" if r["kind"] in KINDS[:2] else r["kind"])==group]
                assert len(block)==(96 if group=="plain" else 48)
                counts={k:sum(z[k] for z,a in block) for k in ("valid","distinct","long")}
                for k in ("go","hit","fresh","mention","repaired","spoiled","net","strict",
                          "long_strict","related","value10"):
                    counts[k]=sum(a[k] for z,a in block)
                keys={(r["panel"],r["j"]) for r,a in block if a["strict"]}
                values.append(dict(rule=mode,held=held,task=group,n=len(block),
                              prompts=len(keys),**counts))
    idx={(r["task"],r["rule"]):r for r in values if r["held"]}
    p=idx["plain","choose"]
    choices=[outcomes(r,"choose",ds["choose"]) for r,ds in zip(rows,decisions,strict=True)]
    test=timing(rows,choices)
    edge=min(p["value10"]-idx["plain",m]["value10"]
             for m in ("all","never","confidence","wording","shuffled","exchange"))
    lost=max(idx[v,"never"]["hit"]-idx[v,"choose"]["hit"] for v in ("job","object"))
    behavior=p["hit"]>=24 and p["net"]>=8 and p["spoiled"]<=2
    support=p["strict"]>=6 and p["prompts"]>=3 and p["long_strict"]>=3
    ok=behavior and support and edge>=20 and lost<=1 and 20*test["extreme"]<=test["flips"]
    return dict(totals=values,timing=dict(**test,edge10=edge,max_loss=lost,
                behavior=int(behavior),support=int(support),passed=int(ok)))
