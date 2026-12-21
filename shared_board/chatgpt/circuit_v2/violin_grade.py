"""VIOLIN. No grader or latent facts are passed to the free generator."""
from collections import Counter,defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import violin_cases as deck
from violin_cases import WORLDS,WORDINGS,QUERIES,TELLINGS,AXES,LIMIT,signature

KEYS=("correct","literal","one_word","domain","words","length","limit","blocked","blind",
      "first","last","keyword","seen","best","among_five","top_symbol","prefix_gold")


def group(rows,tag):
    assert len(rows)==512
    by_case=defaultdict(list)
    flip=[]
    kinds=[]
    expect=0
    for r in rows:
        by_case[r["j"]].append(r)
    whole=[]
    active=[]
    for name in ("all",*QUERIES):
        selected=[z for z in rows if name=="all" or z["question"]==name]
        kinds.append(dict(**tag,question=name,n=len(selected),**{k:sum(z[k] for z in selected) for k in KEYS},
                 variants=len({z["answer"] for z in selected})))
    for j in range(WORLDS):
        sub=by_case[j]
        assert [r["question"] for r in sub]==list(QUERIES)
        diff=deck.gold(j)[4]!=deck.gold(j)[5]
        expect+=int(diff)
        bits=[r["correct"] for r in sub]
        whole.append(dict(**tag,j=j,complete=int(all(bits)),answers=sum(bits),split=int(diff),
                   actual_belief=bits[4]*bits[5],belief=bits[5],
                   first_error=next((n for n,v in zip(QUERIES,bits,strict=True) if not v),"clear"),
                   first_all=int(all(r["first"] for r in sub)),last_all=int(all(r["last"] for r in sub)),
                   keyword_all=int(all(r["keyword"] for r in sub)),blank_all=int(all(r["blind"] for r in sub))))
    assert expect==16
    for bit,axis in enumerate((*AXES,"matched_words")):
        step=3 if axis=="matched_words" else 1<<bit
        results=[]
        for q,k in enumerate(QUERIES):
            tests=[]
            for j in range(WORLDS):
                l=j^step
                if l<=j:
                    continue
                a,b=by_case[j][q],by_case[l][q]
                changed=int(deck.gold(j)[q]!=deck.gold(l)[q])
                same=int(a["answer"]==b["answer"])
                both=a["correct"]*b["correct"]
                tests.append([changed,changed*both,changed*(1-same),1-changed,
                              (1-changed)*same,(1-changed)*both])
            assert len(tests)==WORLDS//2
            counts=[sum(x) for x in zip(*tests,strict=True)]
            results.append(counts)
            flip.append(dict(**tag,axis=axis,question=k,**dict(zip(
                ("changes","followed","any_change","stable","same","right_stable"),counts,strict=True))))
        n=sum(r[0] for r in results)
        yes=sum(r[1] for r in results)
        if n and bit<len(AXES):
            active.append(int(yes*4>=3*n))
    all_correct=sum(v["complete"] for v in whole)
    stat=dict(**tag,all_eight=all_correct,correct=sum(z["correct"] for z in rows),
            separate=sum(v["actual_belief"]*v["split"] for v in whole),
            unseen_belief=sum(v["belief"]*v["split"] for v in whole),
            flip_axes=sum(active),required=len(active),passed=int(all_correct>=48 and all(active)))
    assert len(active)==5
    return dict(tasks=kinds,flips=flip,worlds=whole),stat


def audit(doc,enc):
    # enc maps a generated ASCII string to its normal text pieces. The
    # consultation below is only for measuring the *already emitted* answer.
    out=defaultdict(list)
    groups=[]
    blank=doc["empty"]
    assert len(blank)==16
    seen=set()
    recorded=doc["branches"]
    assert len(recorded)==2*WORLDS*2*len(QUERIES)
    bundle={(r["telling"],r["wording"],r["j"],r["q"]):r for r in recorded}
    assert len(bundle)==len(recorded)
    combined=Counter()
    for v in TELLINGS:
        for t,w in enumerate(WORDINGS):
            tag=dict(telling=v,wording=w)
            details=[]
            for j in range(WORLDS):
                story=deck.tell(j,v)
                for q,query in enumerate(QUERIES):
                    raw=bundle[v,t,j,q]
                    utterance=story+" "+deck.ask(t,q)
                    assert raw["input"]==signature(enc(utterance))
                    seen.add(raw["input"])
                    y=deck.gold(j)[q]
                    r=raw["reply"]
                    checks=deck.grade(r,y,q)
                    cue=blank[8*t+q]
                    assert (cue["wording"],cue["q"])==(t,q)
                    blind=deck.grade(cue["reply"],y,q)["correct"]
                    heuristics=deck.shortcuts(story,q)
                    key=enc(y)
                    assert key[0]==raw["first_gold"]
                    first=(r["ids"]+[3])[0]
                    assert first==raw["winner"]
                    rank=raw["rank"]
                    assert 1<=rank<=4096
                    rec=dict(**tag,j=j,question=query,**checks,blind=blind,
                        **{n:int(g==y) for n,g in heuristics.items()},proof=raw["state"],
                        word=signature(y),address=raw["input"],rank=rank,ties=raw["ties"],
                        best=int(rank==1),among_five=int(rank<=5),top_symbol=int(key[0]==first),
                        seen=int(0<raw["p_gold"]),prob=raw["p_gold"],winning=raw["p_winner"],
                        prefix_gold=int(r["ids"][:len(key)]==key),prefix=raw["initial"])
                    details.append(rec)
            results,g=group(details,tag)
            for vname,block in results.items():
                out[vname].extend(block)
            groups.append(g)
            combined.update(r["j"] for r in results["worlds"] if r["complete"])
            out["items"].extend(details)
    assert len(seen)==2048
    total=sum(int(v==4) for v in combined.values())
    gate=dict(complete_all=total,panels=sum(g["passed"] for g in groups),
           passed=int(total>=40 and all(g["passed"] for g in groups)))
    return dict(out,panels=groups),gate
