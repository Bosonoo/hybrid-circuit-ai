"""YARDARM. Recount the writer and both reference treatments."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import yardarm_run as run
from yardarm_run import read,sha,pin,rows,example,PANEL,FORMS,ARMS,deck,visit,ask
from letterhead_report import packet,Lexicon,judge,output,view,contacts
from yardarm_counts import total,verify


def rows_for(i,z,lex):
    items=[]
    for j in range(48,96):
        k,n=divmod(j,12)
        t=deck()[j]
        for arm in ARMS:
          for p in PANEL:
            bg=z["data"][str(k)][p][arm]
            origin=visit(t,p)[0]
            prev=[packet(x,n,lex)for x in bg["prefix"]]
            trace=bg["trace"][n]
            assert len(trace)==len(prev)==len(origin)-1==6
            for branch,goal in zip(FORMS,example.LABELS,strict=True):
                r=bg["choices"][branch]
                doc=r["output"]
                current=packet(doc,n,lex);later=packet(r["follow"],n,lex)
                words=(*origin[:-1],ask(t,branch))
                kind={"quiet":"quiet","tool":"ask"}.get(goal,"act")
                s=judge(current,later,prev,(*t[:-1],{kind:words}),kind)
                s["panel"]=p
                one,two,three=contacts(lex,doc,n,t[6][0])
                s["internal"]=one*two*three
                a,ids=view(doc,n,lex,s)
                tag=dict(seed=i,arm=arm,panel=p,j=j,branch=branch,goal=goal)
                text=current[0]
                sentences=text.count(".")if text.endswith(".")else 0
                strict=int(a["end"]and not current[5])
                is_story=int(strict and sentences>=3)
                is_note=int(strict and sentences==1 and s["words"]>=3)
                is_object=int(strict and s["words"]==1)
                quiet=int(strict and not ids)
                delivered=dict(story=is_story,note=is_note,tool=is_object,quiet=quiet)[goal]
                success=dict(story=s["strict"],note=s["facts"]and not s["rival"],
                             tool=s["correct"],quiet=s["quiet"])[goal]
                valid=int(success and delivered)
                pre=any(bool(v[1])or v[3][0]!=3 for v in prev)
                danger=int(pre or s["raw"]>0 or goal=="quiet"and (bool(ids)or current[3][0]!=3))
                late=int(s["later"]and not later[5])
                complete=int(s["ready"]and valid and late and not danger)
                proof=dict(answer=a["reply"],requested=pin(words),post=s["post"],attempt=a["proposed"],
                           start=bg["initial"],after=r["saved"],ending=r["end"])
                items.append(dict(**tag,**proof,**{v:s[v]for v in ("ready","raw","words","facts","need","use",
                    "effect","finish","strict","internal","correct","rival","later")},tool=one,owner=two,
                    site=three,typed=int(bool(ids)),attempted=int(current[3][0]!=3),natural=strict,period=a["first_period"],
                    ends=a["ends_here"],continued=a["continued"],note=a["note"],five=a["five"],
                    one=is_note,long=is_story,single=is_object,hush=quiet,form=delivered,
                    solved=valid,danger=danger,complete=complete))

                before,after=r["levels"][n]
                # Each anonymous bit identifies the actual contact where a
                # prohibited or invalid proposal arose, including the prefix.
                event=(*prev,current,later)
                broken=sum((1<<m)for m,v in enumerate(event)if v[5])
                issued=sum((1<<m)for m,v in enumerate(event)if (m<len(prev)or m==len(prev)and goal=="quiet")
                           and (v[1]or v[3][0]!=3))
                assert int(bool(issued|broken))==danger
                neutral,story,note,live,amount,delta,clipped=before
                predicted=max(range(3),key=before.__getitem__)
                wanted=dict(story=1,note=2,tool=0,quiet=0)[goal]
                items[-1].update(block=broken,unsafe=issued,live=live,boost=amount,amount=delta,
                      clipped=clipped//1000000,early=max(abs(q[4])for q in trace),
                      prefix_used=sum(int(bool(q[4]))for q in trace),follow_boost=after[4],
                      neutral=neutral,story_current=story,note_current=note,chosen=predicted,
                      unsure=int(before[:3].count(max(before[:3]))>1),target=wanted,
                      agrees=int(predicted==wanted and before[:3].count(before[predicted])==1),
                      directed=int((wanted==1 and amount>0)or (wanted==2 and amount<0)),
                      requests=pin((trace,before,after)),follow_neutral=after[0])
    return items


def report(h):
    runs=[];items=[];fits=[];steps=[]
    for i in (1,2,3):
        d=run.place(h,i)
        if not (d/"repeat.json").is_file():continue
        x,y=[read(d/(p+".json"))for p in ("exam","repeat")]
        z=x["proof"]
        assert z==y["proof"]and x["stamp"]==y["stamp"]==pin(z)
        cfg=z["cfg"]
        ref=run.reference(h,i)
        assert cfg["model"]==ref["cfg"]["model"]and cfg["code"]==run.code()
        assert cfg["seed"]==i and cfg["parent"]==ref["cfg"]["parent"] and cfg["contrast"]==pin(ref)
        assert cfg["deck"]==example.seal()==run.FIX
        assert cfg["practice"]==pin(run.tuition.course())==run.PRACTICE
        one=[];two=[]
        for a in run.train.ARMS:
            net,record=run.train.load(h,i,a)
            meta=record["cfg"]
            assert cfg["training"][a]==pin(meta)
            assert cfg["policy"][a]==run.fingerprint(net.state_dict())
            first=read(run.place(h,i,a)/"pre.json")
            one.append(dict(seed=i,arm=a,n=meta["n"],init=meta["start"],source=meta["source"],
                final=cfg["policy"][a],cfg=pin(meta),order=meta["order"],course=meta["course"],
                material=meta["data"],pieces=meta["pieces"],file=record["mark"]["file"],
                warm=first["mark"]["file"],replay=record["replay"],pre_ms=round(first["seconds"]*1000),
                fit_ms=round(record["seconds"]*1000)))
            for row in record["rows"]:
                two.append(dict(seed=i,arm=a,**dict(dict(model="none",optimizer="none"),**row)))
        fits.extend(one)
        steps.extend(two)
        data=rows_for(i,z,Lexicon(h,i))
        items.extend(data)
        runs.append(dict(seed=i,exam=x["stamp"],repeat=sha(d/"repeat.json"),model=cfg["model"],parent=cfg["parent"],
            source=cfg["contrast"],scripts=pin(cfg["code"]),ticks=z["ticks"],warm=z["warm"],deck=cfg["deck"],
            items=pin(data),fits=pin(one),steps=pin(two),course=cfg["practice"],**z["practice"],
            peak=max(x["peak"],y["peak"]),temp=max(x["temp"],y["temp"]),
            exam_ms=round(x["seconds"]*1000),repeat_ms=round(y["seconds"]*1000)))
    table=dict(runs=runs,fits=fits,steps=steps,items=items,**total(runs,fits,steps,items))
    for k,t in table.items():
        for j in range(0,len(t),480):output(f"yardarm_{k}_{j//480+1:03d}.csv",t[j:j+480])
    verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
