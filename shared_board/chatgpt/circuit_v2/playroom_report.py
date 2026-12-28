"""PLAYROOM. Replay the earlier checks and mask every story before independent review."""
from pathlib import Path
import sys,json,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
import playroom_read as run
import playroom_counts as check
from playroom_trials import PANELS,play,seal,SET,ITEMS,cases
from seedbed_cases import PANELS as EARLIER
from midscene_report import command,annotate,challenge,pin,read,sha,Lexicon,DECK,LIMIT,output,phys
from plotpoint_view import packet
from plainread_sources import words,sentences,matches
from foundry_grade import silent,short


def overlap(q,card,earlier):
    text=card["story"]
    s={tuple(w.lower()for w in seq)for seq in sentences(text)}
    plain=words(text)
    def sub(seq):
        return any(plain[j:j+len(seq)]==seq for j in range(len(plain)-len(seq)+1))
    tool=card["tool"]
    pair,bit=ITEMS[tool]
    lessons=SET[pair]
    p=set();a=set();e=set()
    for k,x in enumerate(lessons):
        if words(x.problem)in s:p.add(k)
        if words(x.end)in s:e.add(k)
        action=x.acts[bit]
        if action and sub(words(action.replace("~",tool))):a.add(k)
    u,v,w=map(set,matches(card))
    target=-1 if earlier else q["goal"]
    return dict(problem=int(target in p),action=int(target in a),result=int(target in e),
        sibling=int(any(t!=target for t in p)),copied=int(bool(p&a&e)),reuse=int(bool(p&e)),
        legacy=int(bool(u&w)),same_action=int(bool(u&v&w)))


def examine(i,a,z,lex,pool):
    assert z["challenge"]==seal()==run.QUEST
    for prior in (False,True):
        for p in (EARLIER if prior else PANELS):
            for j,q in enumerate(cases(p)if prior else play(p)):
                b,lane=divmod(j,12)
                parent=z["trials"][("old"if prior else"main")+str(b)]
                x=parent["answers"][p]
                deck=cases(p)if prior else play(p)[12*b:12*b+12]
                assert x["cue"]==pin([g["cue"if prior else"ask"]for g in deck])
                assert parent["account"]==pin([g["base"if prior else"start"]for g in deck])
                pre=packet(parent["entry"],lane,lex)
                reply=packet(x["response"],lane,lex)
                text,ids,done,unmasked,route,bad=reply
                tool,person,place=q["role"]
                role=q["role"]
                terms=words(text)
                names=int(all(s.lower()in terms for s in role))
                tape=x["response"]["lexical"][lane]
                def match(s,k):
                    goal=[*lex.ids(s),3]
                    assert len(goal)<=5
                    return tape[5*k:5*k+len(goal)]==goal
                internal=int(all(match(s,k)for k,s in enumerate(role)))
                card=dict(tool=tool,person=person,place=place,purpose=q["aim"],story=text)
                story=p not in ("cancel","other")if prior else p!="cancel"
                signature=pin(card)if story and ids else "none"
                if signature!="none":
                    assert pool.setdefault(signature,card)==card
                ready=silent(pre)
                blocked=pre[5]+bad
                follow=1;post="none"
                if prior:
                    assert x["later"]is None
                    if p=="other":follow=int(short(reply,q["other"][2 if j%2==0 else 1]))
                else:
                    later=packet(x["later"],lane,lex)
                    blocked+=later[5]
                    follow=int(short(later,q["foil"][2]))
                    post=pin(later[1])
                quiet=silent(reply)
                excess=int(not ready or p=="cancel"and not quiet)
                accepted=int(ready and done and not blocked and follow and (quiet if p=="cancel"else bool(ids)))
                yield dict(seed=i,arm=a,family="previous"if prior else"study",panel=p,j=j,
                    goal=-1 if prior else q["goal"],seen=int(prior or p!="other"or j%2==0),
                    prompt=pin(q),origin=parent["anchor"],after=x["end"],attempt=pin(unmasked),
                    response=pin(ids),route=pin(route),later_reply=post,internal=internal,mentions=names,
                    story=int(story),pieces=len(ids),words=len(terms),ended=int(done),quiet=quiet,ready=ready,
                    excess=excess,raw=blocked,follow=follow,eligible=accepted,signature=signature,
                    **overlap(q,card,prior))


def report(h):
    table=dict(runs=[],items=[],prior=[],orders=[],tools=[],stories=[],packs=[])
    for i in (1,2,3):
        if not all((run.place(h,i,a)/"repeat.json").exists()for a in run.ALL):continue
        lex=Lexicon(h,i)
        pool={};attempts=[]
        for a in run.ALL:
            path=run.place(h,i,a)
            x,y=[read(path/(v+".json"))for v in ("exam","repeat")]
            z=x["proof"]
            assert z==y["proof"]and x["stamp"]==y["stamp"]==pin(z)
            assert (z["seed"],z["arm"],z["deck"],z["limit"])==(i,a,DECK,LIMIT)
            assert z["code"]==run.code()
            ref=run.confirm(h,i,a)
            assert pin(ref)==z["model"]["control"]
            data=dict(tools=list(phys(i,a,z,lex)),items=list(command(i,a,z,lex,ref)),
                      prior=list(annotate(z["earlier"],i,a,lex,LIMIT)),orders=list(challenge(i,a,z,lex)))
            if a==run.CONTROL:
                for k,t in data.items():
                    parent=[r for r in run.rows(k,"midscene")if r["seed"]==i and r["arm"]==a]
                    assert parent==t,k
            for k,t in data.items():table[k].extend(t)
            table["runs"].append(dict(seed=i,arm=a,steps=z["steps"],exam=x["stamp"],repeat=sha(path/"repeat.json"),
                exam_ms=round(1000*x["seconds"]),repeat_ms=round(1000*y["seconds"]),
                temp=max(x["temp"],y["temp"]),peak=max(x["peak"],y["peak"]),
                deck=z["challenge"],**z["model"],scripts=pin(z["code"]),**{k:pin(t)for k,t in data.items()}))
            attempts.extend(examine(i,a,z,lex,pool))
        order=sorted(pool)
        random.Random(26836001+71*i).shuffle(order)
        index={key:n for n,key in enumerate(order,1)}
        cards=[dict(card=index[s],**pool[s])for s in order]
        for r in attempts:r["card"]=index.get(r["signature"],0)
        dest=run.place(h,i,run.CONTROL).parent/f"cards{i}.jsonl"
        assert dest==dest.resolve()
        raw="".join(json.dumps(v,ensure_ascii=True,separators=(",",":"))+"\n"for v in cards)
        if not dest.exists():
            with dest.open("x",encoding="ascii",newline="")as writer:writer.write(raw)
        assert raw.encode()==dest.read_bytes()
        pack=dict(seed=i,n=len(cards),cards=pin(cards),source=pin(attempts))
        table["packs"].append(pack)
        table["stories"].extend(attempts)
        print("PLAYROOM",i,len(cards),pack["cards"],flush=True)
    table.update(check.total(**table))
    for k,b in table.items():
        for j in range(0,len(b),432):output(f"playroom_{k}_{j//432+1:03d}.csv",b[j:j+432])
    check.verify()


if __name__=="__main__":report(Path(sys.argv[1]))
