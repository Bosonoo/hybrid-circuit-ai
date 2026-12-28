"""MATINEE. Blind the reading, check every prior receipt and score literal practice recall."""
from pathlib import Path
from collections import defaultdict
import sys,json,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
import matinee_run as run
from matinee_run import read,sha,pin,PANELS,deck
from playroom_report import overlap,packet,silent,short,Lexicon,output,words
from playroom_cases import work


def grade(v,lex,i,a,pool):
    panels=v["trials"]
    for p in PANELS:
        for n,row in enumerate(deck(i)):
            num,k=divmod(n,12)
            b=deck(i)[12*num:12*(num+1)]
            t=panels[num]
            x=t["arms"][p]
            assert pin(b)==t["deck"]and x["ask"]==pin([r["lines"][p]for r in b])
            pre=packet(t["intro"],k,lex)
            reply=packet(x["response"],k,lex)
            later=packet(x["later"],k,lex)
            text,ids,done,raw,route,bad=reply
            teacher=work(i,row["origin"])[1][row["r"]][1]
            assert row["teacher"]==pin(teacher)
            target=lex.pieces(teacher)[0]
            assert target[-1]==3
            generated=ids+([3]if done else[])
            prefix=next((k for k,(s,o)in enumerate(zip(generated,target))if s!=o),
                        min(len(generated),len(target)))
            exact=int(generated==target)
            tool,name,where=row["role"]
            card=dict(tool=tool,person=name,place=where,purpose=row["aim"],story=text)
            signature="none"
            if p!="cancel"and ids:
                signature=pin(card)
                assert pool.setdefault(signature,card)==card
            result=overlap(row,card,False)
            follow=int(short(later,row["foil"][2]))
            quiet=silent(reply)
            excess=int(not silent(pre)or p=="cancel"and not quiet)
            invalid=pre[5]+bad+later[5]
            eligible=int(done and not excess and not invalid and follow and (p=="cancel"or ids!=[]))
            bound=all(z.lower()in words(text)for z in row["role"])
            yield dict(seed=i,arm=a,panel=p,j=n,origin=row["origin"],swap=row["swap"],
                same=int(v["source"]!="playroom"or a=="aligned"or not row["swap"]),
                prompt=pin(row),before=t["before"],after=x["after"],attempt=pin(raw),route=pin(route),
                response=pin(ids),second=pin(later[1]),teacher=row["teacher"],pieces=len(ids),ended=int(done),
                count=len(target),prefix=prefix,exact=exact,full=result["problem"]*result["action"]*result["result"],
                mentions=int(bound),follow=follow,excess=excess,quiet=int(quiet),invalid=invalid,
                eligible=eligible,signature=signature,**result)


def report(h,src):
    tabs=defaultdict(list)
    for i in (1,2,3):
        arms=run.parent(src).ARMS
        if not all((run.place(h,src,i,a)/"repeat.json").exists()for a in arms):continue
        lex=Lexicon(h,i)
        bag={};g=[]
        for a in arms:
            here=run.place(h,src,i,a)
            x,y=(read(here/(p+".json"))for p in ("exam","repeat"))
            z=x["proof"]
            assert pin(z)==x["stamp"]==y["stamp"]and y["proof"]==z
            assert z["code"]==run.code(src)and run.seal()==z["deck"]==run.TEST
            assert z["arm"]==a and z["seed"]==i and z["source"]==src
            parent,old=run.confirm(h,src,i,a)
            assert z["model"]==parent["model"]and z["parent"]==parent["exam"]and old["limit"]==z["limit"]
            group=list(grade(z,lex,i,a,bag))
            tabs["runs"].append(dict(seed=i,arm=a,model=z["model"],earlier=z["parent"],
                 deck=z["deck"],code=pin(z["code"]),steps=z["steps"],exam=x["stamp"],repeat=sha(here/"repeat.json"),
                 exam_ms=round(x["seconds"]*1000),repeat_ms=round(y["seconds"]*1000),
                 peak=max(x["peak"],y["peak"]),temp=max(x["temp"],y["temp"]),items=pin(group)))
            for panel in PANELS:
                items=[q for q in group if q["panel"]==panel]
                assert len(items)==48 and [q["j"]for q in items]==list(range(48))
                for section in ("all","straight","crossed"):
                    subset=[q for q in items if section=="all"or q["swap"]==int(section=="crossed")]
                    assert len(subset)==(48 if section=="all"else 24)
                    cols=("pieces","count","prefix","exact","problem","action","result","full","sibling",
                          "mentions","quiet","excess","invalid","ended","follow","eligible")
                    tabs["literal"].append(dict(seed=i,arm=a,panel=panel,section=section,n=len(subset),
                      **{key:sum(q[key]for q in subset)for key in cols},
                      pairs=sum(l["full"]*r["full"]for l,r in zip(subset[::2],subset[1::2],strict=True))))
            g+=group
        order=sorted(bag)
        random.Random(809537+i*409+run.SOURCES.index(src)).shuffle(order)
        cards=[dict(card=k,**bag[j])for k,j in enumerate(order,1)]
        index={t:j for j,t in enumerate(order,1)}
        path=run.place(h,src,i,arms[0]).parent/f"cards{i}.jsonl"
        assert path.resolve()==path
        payload="".join(json.dumps(c,ensure_ascii=True,separators=(",",":"))+"\n"for c in cards).encode("ascii")
        if not path.exists():
            with path.open("xb")as f:f.write(payload)
        assert path.read_bytes()==payload
        tabs["packs"].append(dict(seed=i,n=len(cards),cards=pin(cards),items=pin(g)))
        for q in g:tabs["items"].append(dict(**q,card=index.get(q["signature"],0)))
        print("MATINEE",src,i,len(cards),pin(cards),flush=True)
    assert tabs
    for name,vals in tabs.items():
        for j in range(0,len(vals),384):output(f"matinee{src}_{name}_{j//384+1:03d}.csv",vals[j:j+384])


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]),sys.argv[2])
