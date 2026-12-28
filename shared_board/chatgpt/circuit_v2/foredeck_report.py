"""FOREDECK. Verify the examiner's paired reads. No texts in the public tables."""
from pathlib import Path
import sys,json,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
import foredeck_run as f
from seedbed_report import packet,Lexicon,output,matches,words,LESSONS
from foredeck_counts import pin,rows,total,verify


def contact(tape,role,lex):
    assert len(tape)==15
    def seen(k):
        y=[*lex.ids(role[k]),3]
        assert len(y)<=5
        return int(tape[5*k:5*k+len(y)]==y)
    return int(all(seen(k)for k in range(3)))


def evidence(home,i):
    folder=f.path(home,i)
    x,y=[f.read(folder/(p+".json"))for p in ("exam","repeat")]
    z=x["proof"];cfg=z["cfg"]
    assert pin(z)==x["stamp"]==y["stamp"]and z==y["proof"]
    assert cfg["scripts"]==f.config()and cfg["deck"]==f.seal()and cfg["seed"]==i
    parent,base=f.checked(home,i)
    assert cfg["parent"]==parent["exam"]and cfg["model"]==parent["model"]
    lex=Lexicon(home,i)
    table=[];identities=[]
    for p in f.PANELS:
        deck=f.cases(p)
        group=z["turns"][p]
        assert group["natural"]["record"]==base["results"][p]["base"]
        for a in f.ARMS:
            case=group[a];rec=case["record"]
            bad=a.startswith("wrong")
            target="other"if bad else"role"
            at=f.positions(deck,target).tolist()if a!="natural"else-1
            assert case["point"]==at
            for j,q in enumerate(deck):
                txt,ids,stop,raw,_,invalid=packet(rec,j,lex)
                one,two=q["role"],q["other"]
                tape=rec["lexical"][j]
                terms=words(txt)
                role=lambda w:int(all(e.lower()in terms for e in w))
                act=p!="cancel"
                if act and ids:
                    card=dict(tool=one[0],person=one[1],place=one[2],purpose=q["aim"],story=txt)
                    u,v,w=map(set,matches(card))
                    echo=int(any(LESSONS[t][0]==one[0]for t in u&w))
                else:card=None;echo=0
                r=dict(seed=i,arm=a,panel=p,j=j,site=at[j]if a!="natural"else-1,
                    prompt=pin(q["cue"]),reply=pin(ids),attempt=pin(raw),deck=pin(tape),
                    ended=int(stop),pieces=len(ids),invalid=invalid,silent=int(stop and not ids and raw[0]==3),
                    assigned=contact(tape,one,lex),opposite=contact(tape,two,lex),
                    mentioned=role(one),foil=role(two),echo=echo)
                table.append(r);identities.append(card)
    # Same five criteria. Shuffle all unique drafts, including those seen in SEEDBED.
    pool={pin(q):q for q in identities if q}
    order=sorted(pool)
    random.Random(667901+i*1327).shuffle(order)
    keys={s:j+1 for j,s in enumerate(order)}
    cards=[dict(num=keys[s],**pool[s])for s in order]
    for q,r in zip(identities,table,strict=True):
        r["num"]=keys[pin(q)]if q else 0
    run=dict(seed=i,model=cfg["model"],parent=cfg["parent"],code=pin(cfg["scripts"]),ticks=z["ticks"],
             exam=x["stamp"],repeat=f.sha(folder/"repeat.json"),cards=pin(cards),counted=len(cards),
             items=pin(table),exam_ms=round(x["seconds"]*1000),repeat_ms=round(y["seconds"]*1000))
    return run,table,cards


def report(home):
    book=dict(runs=[],items=[])
    for i in (1,2,3):
        d=f.path(home,i)
        if not (d/"repeat.json").is_file():continue
        run,entries,cards=evidence(home,i)
        book["runs"].append(run);book["items"].extend(entries)
        dest=d/"cards.jsonl"
        assert dest==dest.resolve()
        raw="".join(json.dumps(v,ensure_ascii=True,separators=(",",":"))+"\n"for v in cards)
        if not dest.exists():
            with dest.open("x",encoding="ascii",newline="")as writer:writer.write(raw)
        assert raw.encode()==dest.read_bytes()
        print(i,len(cards),run["cards"])
    book.update(total(**book))
    for k,t in book.items():
        for j in range(0,len(t),480):output(f"foredeck_{k}_{j//480+1:03d}.csv",t[j:j+480])
    verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
