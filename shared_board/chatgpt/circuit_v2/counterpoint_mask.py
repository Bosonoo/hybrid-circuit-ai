"""COUNTERPOINT. Verify the simulated histories and prepare masked cards before scoring."""
import sys,math,random,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from counterpoint_run import (place,validate,sha,read,DECK,code,select,LIMIT)
from counterpoint_cases import ARMS,deck,pin
from vignette_report import answer,Lexicon,book,location


def measure(lex,i,a,d,cards):
    assert set(d["data"])=={"0","1"}
    for k in (0,1):
        batch=d["data"][str(k)]
        options=batch["proposals"]
        chosen=select(options)
        assert chosen==batch["chosen"]
        if a=="greedy":
            assert chosen==[0]*12 and options==[options[0]]*4
        for ix in range(12):
            j=12*k+ix
            scene,panel,need,task,tool,_,op,line,roles,more=deck()[j]
            initial=answer(batch["opening"],ix,lex,LIMIT)
            follow=answer(batch["next"],ix,lex,LIMIT)
            later=int(book.grade.g.short(follow,roles[1][2]))
            quiet=lambda v:int(v[2]and not v[1]and v[3][0]==3)
            for n,r in enumerate(options):
                s=answer(r["output"],ix,lex,LIMIT)
                narrative,ids,stopped,raw,_,missed=s
                grade=book.grade.g.content(narrative,roles,False,(set(),set()),stopped)
                length=len(raw)
                probe=r["detail"]
                assert all(all(y==-1 for y in probe[w][ix][length:])for w in ("proposal","mode"))
                before=probe["proposal"][ix][:length]
                mode=probe["mode"][ix][:length]
                assert len(mode)==len(before)==length
                assert all(0<=v<4096 and (v==u or not lex.legal[v])and 0<=u<4096 and lex.legal[u]
                           for v,u in zip(before,mode,strict=True))
                invalid=sum(x!=y for x,y in zip(before,mode,strict=True))
                if a=="greedy":assert before==raw and invalid==missed
                chosen_score=math.fsum(probe["logp"][ix][:length])/length
                key="absent"
                if panel!="cancel"and narrative.strip():
                    card=dict(need=need,facts=roles[0],story=narrative)
                    key=pin(card)
                    assert cards.setdefault(key,card)==card
                active=int(chosen[ix]==n)
                yield dict(seed=i,arm=a,j=j,draw=n,panel=panel,scene=scene,goal=task,tool=tool,
                    case=pin(deck()[j]),view=key,story=pin(ids),attempt=pin(raw),base=pin(before),
                    pieces=length,words=grade["words"],ready=quiet(initial),quiet=quiet(s),ended=int(stopped),
                    open_bad=initial[5],blocked=missed,base_bad=invalid,selected=active,
                    mean_log_e6=round(1.e6*chosen_score),facts=grade["fields"],foreign=grade["opposite"],
                    next_bad=follow[5]if active else 0,later=later if active else 0,
                    next_hash=pin(follow[1])if active else "absent",**location(narrative,roles))


def masked(h,i):
    lex=Lexicon(h,i)
    reference=validate(h,i)
    cards={}
    runs=[]
    out=[]
    controls={}
    for a in ARMS:
        path=place(h,i,a)
        example,replay=[read(path/(w+".json"))for w in ("exam","repeat")]
        d=example["proof"]
        assert d==replay["proof"]and pin(d)==example["stamp"]==replay["stamp"]
        assert (d["seed"],d["arm"],d["deck"],d["limit"])==(i,a,DECK,LIMIT)
        assert d["code"]==code()and d["model"]==reference
        for k,b in d["data"].items():
            assert controls.setdefault(k,(b["initial"],b["opening"]))==(b["initial"],b["opening"])
            if a in ("ordinary","depart"):
                assert controls.setdefault("draw"+k,b["proposals"][0])==b["proposals"][0]
        values=list(measure(lex,i,a,d,cards))
        assert len(values)==96 and len({(x["j"],x["draw"])for x in values})==96
        out.extend(values)
        runs.append(dict(seed=i,arm=a,deck=DECK,model=reference["model"],n=reference["n"],
                    scripts=pin(d["code"]),steps=d["steps"],exam=example["stamp"],repeat=sha(path/"repeat.json"),
                    draw_ticks=sum(b["draw_ticks"]for b in d["data"].values()),
                    setup_ms=round(example["setup"]*1.e3),draw_ms=round(example["draw"]*1.e3),
                    exam_ms=round(example["seconds"]*1.e3),repeat_ms=round(replay["seconds"]*1.e3),
                    temp=max(example["temp"],replay["temp"]),peak=max(example["peak"],replay["peak"])))
    order=sorted(cards)
    random.Random(2849371+i).shuffle(order)
    index={k:j+1 for j,k in enumerate(order)}
    return [cards[k]for k in order],[dict(r,card=index.get(r["view"],0))for r in out],runs


if __name__=="__main__":
    cards,_,_=masked(Path(sys.argv[1]),int(sys.argv[2]))
    print("Reviewed set",pin(cards),len(cards))
    if len(sys.argv)>3:
        for j in range(max(1,int(sys.argv[3])),min(len(cards),int(sys.argv[4]))+1):
            v=cards[j-1]
            print(j,v["need"],"/".join(v["facts"]),json.dumps(v["story"],ensure_ascii=True))
