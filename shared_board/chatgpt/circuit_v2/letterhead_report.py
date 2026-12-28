"""LETTERHEAD. Verify exact states, requests and individual margins against the recorded free tapes."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import letterhead_run as run
import letterhead_counts as counts
from letterhead_run import pin,read,sha,deck,PANEL,FORMS,ask,example
from cargolive_report import packet,Lexicon,judge,output
from loom_counts import rows
from postscript import view,matched


def contacts(lex,record,n,target):
    pieces=record["lexical"][n]
    assert len(pieces)==15
    def good(q):
        y=[*lex.ids(target[q]),3]
        assert len(y)<=5
        return int(y==pieces[5*q:5*q+len(y)])
    return tuple(good(q)for q in range(3))


def pressure(r,n,at,location):
    doc=r["output"]
    seq=doc["tape"]["ids"][n]
    assert len(r["trace"][n])==len(seq)
    if at is None:
        return dict(location=location,reached=0,position=-1,body=0,route_gap=0,final=0,
                    stop=0,raw=0,relay=0,issued=0)
    a,b,c=r["trace"][n][at]
    def flag(y):return int(y==3)
    x=flag(seq[at])
    assert seq[at]>=0 and (abs(c)<=1.e-6 or (c>0)==x)
    u=flag(doc["solo"][n][at])
    # Unrestricted body argmax can select an illegal token.
    assert not u or a>=-1.e-6
    w=int(doc["routes"][n][at]==1)
    assert abs(b)<=1.e-6 or (b>0)==w
    return dict(location=location,reached=1,position=at,body=round(a*1.e6),route_gap=round(b*1.e6),
                final=round(c*1.e6),stop=x,raw=u,relay=w,issued=flag(doc["attempt"][n][at]))


def group(i,z,ref,lex):
    ledger={(v["panel"],v["j"]):v for v in rows("items","cargolive")
            if v["seed"]==i and v["arm"]=="register"}
    items=[];steps=[];compared=[]
    for j in range(48,96):
        k,n=divmod(j,12)
        t=deck()[j]
        twins={}
        for p in PANEL:
            source=ref["data"][str(k)][p]
            bg=z["data"][str(k)][p]
            assert bg["initial"]==source["initial"]
            q=bg["examiner"]
            origin=run.visit(t,p)[0]
            prev=[packet(x,n,lex)for x in source["prefix"]]
            base=q["yes"][n]
            assert all(len(q[v][n])==3 for v in ("yes","opposite","wrong"))
            for branch,goal in zip(FORMS,example.LABELS,strict=True):
                r=bg["choices"][branch]
                if branch=="story":assert all(r[v]==source[v]for v in ("output","saved","follow","end"))
                doc=r["output"]
                current=packet(doc,n,lex);later=packet(r["follow"],n,lex)
                words=(*origin[:-1],ask(t,branch))
                kind={"quiet":"quiet","tool":"ask"}.get(goal,"act")
                s=judge(current,later,prev,(*t[:-1],{kind:words}),kind)
                s["panel"]=p
                if branch=="story":
                    assert all(ledger[p,j][key]==v for key,v in s.items())
                one,two,three=contacts(lex,doc,n,t[6][0])
                s["internal"]=one*two*three
                if branch=="story":assert s["internal"]==ledger[p,j]["internal"]
                a,ids=view(doc,n,lex,s)
                twins[p,branch]=a,ids
                tag=dict(seed=i,panel=p,j=j,branch=branch,goal=goal)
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
                           start=bg["initial"],after=r["saved"],ending=r["end"],inspect=q["start"])
                items.append(dict(**tag,**proof,**{v:s[v]for v in ("ready","raw","words","facts","need","use",
                    "effect","finish","strict","internal","correct","rival","later")},tool=one,owner=two,
                    site=three,near=doc["ties"][n],direct=int(base[0]>1.e-6),all_read=int(min(base)>1.e-6),
                    reverse=int(min(q["opposite"][n])>1.e-6),other=int(q["wrong"][n][0]>1.e-6),
                    gap=round(base[0]*1.e6),weakest=round(min(base)*1.e6),strength=round(q["norm"][n]*1.e6),
                    typed=int(bool(ids)),attempted=int(current[3][0]!=3),natural=strict,period=a["first_period"],
                    ends=a["ends_here"],continued=a["continued"],note=a["note"],five=a["five"],
                    one=is_note,long=is_story,single=is_object,hush=quiet,form=delivered,
                    solved=valid,danger=danger,complete=complete))
                at=a["first_period"]
                for location,pos in (("start",0),("period",at if 0<at<len(current[3])else None),
                                     ("last",len(current[3])-1)):
                    steps.append(dict(**tag,**pressure(r,n,pos,location)))
        for branch in FORMS:
            x=matched(twins["four",branch],twins["early",branch])
            compared.append(dict(seed=i,j=j,branch=branch,**x))
    return items,steps,compared


def report(h):
    table=dict(runs=[],items=[],steps=[],compared=[])
    for i in (1,2,3):
        d=run.place(h,i)
        if not (d/"repeat.json").is_file():continue
        x,y=[read(d/(a+".json"))for a in ("exam","repeat")]
        z=x["proof"]
        cfg=z["cfg"]
        assert z==y["proof"]and pin(z)==x["stamp"]==y["stamp"]
        ref=run.source(h,i)
        assert cfg["model"]==ref["cfg"]["model"]and cfg["code"]==run.code()
        assert cfg["seed"]==i and cfg["parent"]==pin(ref)
        assert cfg["deck"]==example.seal()==run.FIX
        data,steps,compared=group(i,z,ref,Lexicon(h,i))
        table["steps"].extend(steps)
        table["compared"].extend(compared)
        table["items"].extend(data)
        table["runs"].append(dict(seed=i,exam=x["stamp"],repeat=sha(d/"repeat.json"),
            model=cfg["model"],parent=cfg["parent"],scripts=pin(cfg["code"]),ticks=z["ticks"],deck=cfg["deck"],items=pin(data),steps=pin(steps),paired=pin(compared),
            peak=max(x["peak"],y["peak"]),temp=max(x["temp"],y["temp"]),
            exam_ms=round(x["seconds"]*1000),repeat_ms=round(y["seconds"]*1000)))
    table.update(counts.comparisons(**table))
    for k,t in table.items():
        for j in range(0,len(t),480):output(f"letterhead_{k}_{j//480+1:03d}.csv",t[j:j+480])
    counts.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
