"""WORKLIGHT. Keep distinct displays, suppress condition and history identity for reading."""
import sys,json,random
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from worklight_run import previous,validate,deck,place,pin,code,read,LIMIT,DECK,sha,ARMS
from vignette_report import Lexicon,answer,location,book


def measure(lex,i,d,cards,greedy):
    assert set(d["data"])==set(map(str,range(16)))
    for k in range(16):
        batch=d["data"][str(k)]
        for ix in range(12):
            j=k*12+ix
            a,scene,side,branch,need,roles,opening,text,more=deck()[j]
            initial=answer(batch["opening"],ix,lex,LIMIT)
            reply=answer(batch["reply"],ix,lex,LIMIT)
            follow=answer(batch["next"],ix,lex,LIMIT)
            later=int(book.grade.g.short(follow,roles[1][2]))
            quiet=lambda v:int(v[2]and not v[1]and v[3][0]==3)
            narrative,ids,stopped,raw,_,missed=reply
            grade=book.grade.g.content(narrative,roles,False,(set(),set()),stopped)
            key="absent"
            if branch!="cancel"and narrative.strip():
                card=dict(need=need,facts=roles[0],story=narrative)
                key=pin(card)
                assert cards.setdefault(key,card)==card
            seen=a=="working"and branch.startswith("new")
            match=0
            if seen:
                run,idx=divmod(6*scene+int(branch[-1])*2+side,12)
                base=greedy["data"][str(run)]
                v=answer(base["proposals"][0]["output"],idx,lex,LIMIT)
                f=answer(base["next"],idx,lex,LIMIT)
                match=int((raw,ids,follow[3],follow[1])==(v[3],v[1],f[3],f[1]))
            yield dict(seed=i,j=j,arm=a,scene=scene,side=side,branch=branch,case=pin(deck()[j]),
                 view=key,story=pin(ids),attempt=pin(raw),pieces=len(raw),words=grade["words"],
                 ready=quiet(initial),quiet=quiet(reply),ended=int(stopped),open_bad=initial[5],
                 blocked=missed,facts=grade["fields"],foreign=grade["opposite"],
                 next_bad=follow[5],later=later,next_hash=pin(follow[1]),overlap=int(seen),match=match,
                 **location(narrative,roles))


def masked(h,i):
    lex=Lexicon(h,i)
    reference=validate(h,i)
    cards={}
    path=place(h,i)
    example,replay=[read(path/(w+".json"))for w in ("exam","repeat")]
    d=example["proof"]
    assert d==replay["proof"]and pin(d)==example["stamp"]==replay["stamp"]
    assert (d["seed"],d["deck"],d["limit"])==(i,DECK,LIMIT)
    assert d["code"]==code()and d["model"]==reference
    check=previous.place(h,i,"greedy")
    u,v=[read(check/(w+".json"))for w in ("exam","repeat")]
    y=u["proof"]
    assert y==v["proof"]and pin(y)==u["stamp"]==v["stamp"]
    assert (y["seed"],y["model"],y["deck"],y["code"])==(i,reference,previous.DECK,previous.code())
    out=list(measure(lex,i,d,cards,y))
    assert len(out)==192
    runs=[dict(seed=i,deck=DECK,model=reference["model"],n=reference["n"],control=u["stamp"],
             scripts=pin(d["code"]),steps=d["steps"],exam=example["stamp"],repeat=sha(path/"repeat.json"),
             exam_ms=round(example["seconds"]*1.e3),repeat_ms=round(replay["seconds"]*1.e3),
             temp=max(example["temp"],replay["temp"]),peak=max(example["peak"],replay["peak"]))]
    order=sorted(cards)
    random.Random(2810841+i).shuffle(order)
    index={k:j+1 for j,k in enumerate(order)}
    return [cards[k]for k in order],[dict(r,card=index.get(r["view"],0))for r in out],runs


if __name__=="__main__":
    cards,_,_=masked(Path(sys.argv[1]),int(sys.argv[2]))
    print("Reviewed set",pin(cards),len(cards))
    if len(sys.argv)>3:
        for j in range(max(1,int(sys.argv[3])),min(len(cards),int(sys.argv[4]))+1):
            v=cards[j-1]
            print(j,v["need"],"/".join(v["facts"]),json.dumps(v["story"],ensure_ascii=True))
