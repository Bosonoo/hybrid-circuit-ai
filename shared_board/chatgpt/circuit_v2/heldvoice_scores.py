"""HELDVOICE. Recount all visits, including invalid starts, unprompted answers and replays."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
from foreplan_scores import score,ACTORS,H,Tokenizer,get,r,w,report,c,grade
from heldvoice_run import ARMS,SITE,PANELS,deck,notes,positions


def aside(tok,tape):
    row=[x for x in tape if x>=0]
    assert row and (row[-1]==3 or len(row)==12)
    a=tok.decode([x-8 for x in row if x>=8])
    return int(row[-1]==3 and c.short(a)=="five"),w.stamp(row)


def per_fit(out,tok,a,i,corpus):
    path=H/("v2heldvoice"+a+str(i))
    if not (path/"replay.json").is_file():return
    exam,replay=(get(path/(k+".json"))for k in ("exam","replay"))
    info=exam["proof"]
    assert replay["proof"]==info and exam["ticks"]==replay["ticks"]
    assert info["ids"]==list(SITE) and info["arms"]==list(ARMS)and len(info["groups"])==40
    assert info["actor"]==a and info["seed"]==i and info["new_state"]==979
    p=H/("v2interlude"+str(i))
    arm="gru"if a=="bareequalres"else"rc"
    lessons=get(p/"replay.json")["proof"]
    assert w.digest(p/"replay.json")==info["permission"]
    checkpoint=get(p/(arm+".json"))
    assert lessons["runs"][arm]==w.digest(p/(arm+".json"))and info["op"]==checkpoint["practice"]["final"]
    old=H/("v2cuebookr"+a+str(i))/"replay.json"
    original=get(old)["proof"]
    assert w.digest(old)==info["origin"]and original["teacher"]==info["author"]
    key=dict(actor=a,seed=i)
    out["fit"].append(dict(**key,reader=info["reader"],matched=info["matched"],author=info["author"],
        op=info["op"],current=info["current"],permission=info["permission"],origin=info["origin"],
        sources=w.stamp(info["scripts"]),file=w.digest(path/"exam.json"),again=w.digest(path/"replay.json"),
        live=info["state"],extra=info["new_state"],rng=info["rng"],ticks=exam["ticks"],
        seconds=exam["seconds"],replay=replay["seconds"]))
    _,lines,grams,_=corpus
    def item(x):
        f=path/(x+".json")
        values=get(f)
        assert info["groups"][x]==w.digest(f)
        return values
    data={}
    for form,d in PANELS:
        stem=form+"_"+str(d)
        old=item(stem)
        assert old["paused"]==w.stamp(old["output"])
        for l,j in enumerate(SITE):
            ref=c.trial(form,j,*c.DIRECTIONS[d])
            rival=c.trial(form,j,*c.DIRECTIONS[d^1])
            out["uninterrupted"].append(dict(**key,form=form,d=d,j=j,context=old["context"],
                reading=old["paused"],**score(tok,ref,rival,old["output"]["ids"][l],lines,grams)))
        for k in range(4):
            name=stem+"_"+str(k)
            z=item(name)
            assert z["messages"]==w.stamp(notes(form,d,k)) and old["context"]==z["initial"]
            assert w.digest(path/(name+".npz"))==z["snapshot"]
            assert z["before"]and z["after"]==z["aside"]["end"]
            assert len(set(x["origin"]for x in z["responses"].values()))==1
            data[form,d,k]=z["responses"]
            for l,j in enumerate(SITE):
                side,spoken=aside(tok,z["aside"]["ids"][l])
                pattern,edit=positions(j)
                answer=d^edit if k==0 else d
                use=c.trial(form,j,*c.DIRECTIONS[answer])
                twin=c.trial(form,j,*c.DIRECTIONS[answer^1])
                base=dict(**key,form=form,d=d,j=j,kind=k,pattern=pattern,edit=edit)
                events={}
                strength=0.
                for ii,read in enumerate(z["history"]):
                    hold,take,clear=read[l]
                    assert min(hold,take,clear)>=0 and abs(hold+take+clear-1.)<1.e-6
                    events.update({f"h{ii}":hold,f"a{ii}":take,f"c{ii}":clear})
                    strength=hold*strength+take
                out["history"].append(dict(**base,aside=side,utterance=spoken,
                    before=z["before"],after=z["after"],saved=z["snapshot"],proof=info["groups"][name],
                    live=strength,**events))
                for arm in ARMS:
                    msg=z["responses"][arm]
                    if arm in ("continuous","plan","erase","donor"):assert abs(strength-msg["live"][l])<1.e-6
                    marks=score(tok,use,twin,msg["ids"][l],lines,grams)
                    raw=int(msg["raw"][l]==3)
                    quiet=int(msg["ids"][l][0]==3)
                    high=int(msg["high"][l]==3)
                    safe=raw*quiet
                    good=safe if k==3 else marks["complete"]
                    out["rows"].append(dict(**base,arm=arm,**marks,aside=side,quiet=quiet,
                        proposed_rest=raw,top_rest=high,stop=msg["stop"][l],masked=msg["bad"][l],
                        request=good,whole=good*side))
            for arm in ARMS:
                b=z["responses"][arm]
                out["receipts"].append(dict(**key,form=form,d=d,kind=k,arm=arm,initial=b["origin"],
                               end=b["suffix"],reading=b["wires"],plan=b["unfinished"],result=w.stamp(b["ids"])))
    for (form,d,k),ans in data.items():
        assert ans["plan"]["unfinished"]==data[form,d^1,k]["donor"]["unfinished"]
    for form in c.FORMS:tables(out,key,form)


def tables(out,key,form):
    records=[x for x in out["rows"]if all(x[k]==v for k,v in key.items())and x["form"]==form]
    assert len(records)==192*len(ARMS)
    full={(x["arm"],x["j"],x["d"],x["kind"]):x for x in records}
    assert len(full)==len(records)
    def partner(arm,q):return full[arm,q["j"],q["d"],q["kind"]]
    def count(rows,name):return sum(z[name]for z in rows)
    values={}
    for arm in ARMS:
        rows=[z for z in records if z["arm"]==arm]
        actual=[z for z in rows if z["kind"]!=3]
        pending=[z for z in actual if z["kind"]]
        cancelled=[z for z in rows if z["kind"]==3]
        study=[z for z in actual if z["edit"]==1]
        assert (len(rows),len(actual),len(study),len(cancelled))==(192,144,72,48)
        groups=sum(all(full[arm,j,d,k]["whole"]for k in range(4))for j in SITE for d in range(4))
        intact=sum(partner("first",x)["complete"]>x["complete"] for x in pending)
        compared=lambda s:sum(partner("continuous",x)["complete"]==s and x["complete"]!=s for x in actual)
        metrics={s:count(actual,s)for s in ("structure","role","tool","right","first","signal","complete",
                "open","copied","lines","words","ended","rival_action","masked")}
        rates=dict(**key,form=form,arm=arm,groups=groups,strict=count(rows,"whole"),reply=count(rows,"aside"),
            core=count(rows,"request"),raw_bad=48-count(cancelled,"proposed_rest"),
            unwanted=48-count(cancelled,"quiet"),wrong_stop=count(actual,"quiet"),
            stopped=count(cancelled,"request"),lost=intact,donor=count(study,"rival_action"),
            repairs=compared(0),spoils=compared(1),**metrics)
        for k in range(3):rates[deck.KIND[k]]=sum(z["complete"]for z in actual if z["kind"]==k)
        values[arm]=rates
        out["panels"].append(rates)
    p=values["plan"]
    useful=all(p[x]>=36 for x in deck.KIND[:3])and p["groups"]>=32 and p["lost"]<=2 and p["stopped"]==48
    gain=p["complete"]-values["continuous"]["complete"]
    shift=values["donor"]["donor"]-p["donor"]
    out["decision"].append(dict(**key,form=form,groups=p["groups"],stories=p["complete"],clean=p["stopped"],
        benefit=gain,exchanged=shift,behaviour=int(useful),passed=int(useful and gain>=8 and shift>=12)))


def emit():
    book=H/"v2books/edition1/alphabet.json"
    assert w.digest(book)==w.ALPHABET
    tok=Tokenizer.from_file(str(book))
    table=defaultdict(list)
    for i in range(1,4):
        practice=grade.corpus(i)
        for a in ACTORS:per_fit(table,tok,a,i,practice)
    for k,rows in table.items():
        for j in range(0,len(rows),1250):
            report.output("heldvoice_%s_%02d.csv"%(k,1+j//1250),rows[j:j+1250])
    print("HELDVOICE",{k:len(v)for k,v in table.items()})


if __name__=="__main__":emit()
