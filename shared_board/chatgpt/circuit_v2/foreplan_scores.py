"""Examine frozen decisions without exporting prose, labels or state."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cuebook_scores import ACTORS,H,Tokenizer,get,r,w,report,c,grade
from verbclock import occurrences,which
from foreplan_run import ARMS,IDX,PANEL

COUNTS=("structure","role","tool","signal","named_again","first","right","rival","rival_action",
 "complete","open","words","lines","copied","spans","seen","after","same","ended","few","possible","known",
 "same_as_original","masked")


def score(tok,ref,twin,draft,lines,grams):
    ended=int(bool(draft)and draft[-1]==3)
    ids=draft[:len(draft)-ended]
    assert len(draft)==192 or ended
    assert all(8<=k<4096 for k in ids)
    seq=[i-8 for i in ids]
    text=tok.decode(seq)
    z=c.story(ref,dict(text=text,ids=ids,reason="end"if ended else"limit",blocked=0))
    parts=grade.sentences(text)
    six=grade.ngrams(text,6)
    def actions(x):return list(occurrences(text,x["tool"]))
    own=actions(ref)
    other=actions(twin)
    recognized=[(pos,begin,k,d)for d,items in enumerate((own,other))for pos,begin,k,n in items if k>=0]
    a,p,k,d=min(recognized) if recognized else (-1,None,-1,-1)
    step=which(tok,text,seq,p)if p is not None else -1
    first=int(k==1 and d==0)
    right=int(any(x[2]==1 for x in own))
    other_use=int(any(x[2]==1 for x in other))
    triple=z["structure"]*z["role"]*z["tool"]*z["signal"]
    return dict(**{k:z[k]for k in ("structure","role","tool","signal","named_again","words")},
                first=first,right=right,rival=int(bool(other)),rival_action=other_use,
                complete=triple*right,open=triple,site=step,known=int(bool(recognized)),
                possible=int(step>=24),ended=ended,few=int(len(ids)<24),lines=len(parts),
                copied=sum(x in lines for x in parts),spans=len(six),seen=sum(x in grams for x in six),
                text=c.signature(text),issued=w.stamp(draft),pieces=len(draft))


def measure(table,tok,a,i,practice):
    p=H/("v2foreplan"+a+str(i))
    if not(p/"replay.json").exists():return
    run=get(p/"exam.json")
    reverse=get(p/"replay.json")
    meta=run["proof"]
    assert reverse["proof"]==meta and reverse["ticks"]==run["ticks"]
    assert meta["actor"]==a and meta["seed"]==i and meta["width"]==192
    assert meta["ids"]==list(IDX) and meta["arms"]==list(ARMS)
    prev=H/("v2cuebookr"+a+str(i))
    proof=get(prev/"replay.json")["proof"]
    assert w.digest(prev/"replay.json")==meta["origin"]
    assert proof["teacher"]==meta["author"] and proof["learnt"]==meta["training"]
    assert get(prev/"settings.json")["reader"]==meta["reader"]
    assert get(prev/"training.json")["records"]["linked"]["last"]==meta["current"]
    key=dict(actor=a,seed=i,reader_match=meta["matched"])
    table["fits"].append(dict(**key,seconds=run["seconds"],repeat=reverse["seconds"],ticks=run["ticks"],
        **{k:meta[k]for k in ("author","reader","current","clock","deck","state","width","settings","training","origin")},
        exam=w.digest(p/"exam.json"),replay=w.digest(p/"replay.json"),source=w.stamp(meta["files"])))
    _,lines,grams,_=practice
    for f,d in PANEL:
        name="%s_%d"%(f,d)
        raw=get(p/(name+".json"))
        assert meta["groups"][name]==w.digest(p/(name+".json"))
        assert raw["snapshot"]==w.digest(p/(name+".npz"))
        arms=raw["arms"]
        assert set(arms)==set(ARMS) and arms["carry"]==arms["continuous"]
        scope=dict(**key,form=f,d=d)
        parent=[]
        for g in (0,1):
            fname=r.part((f,d,g))
            path=prev/("linked_"+fname)
            batch=get(path)["output"]["story"]
            assert w.digest(path)==proof["results"]["linked"][fname]
            parent.extend([[x for x in t if x>=0]for t in batch["ids"]])
        for arm in ARMS:
            obs=arms[arm]
            assert len(obs["ids"])==len(obs["masked"])==12
            table["paths"].append(dict(**scope,arm=arm,start=raw["start"],state=raw["checkpoint"],
                deposit=raw["held"],other=raw["donors"].get(arm,raw["held"]) if arm!="brief"else raw["donors"]["erase"],
                live=raw["at24"],file=raw["snapshot"],trace=obs["trace"],end=obs["end"],result=meta["groups"][name]))
            for n,j in enumerate(IDX):
                ref=c.trial(f,j,*c.DIRECTIONS[d])
                twin=c.trial(f,j,*c.DIRECTIONS[d^1])
                draft=obs["ids"][n]
                original=arms["carry"]["ids"][n]
                limit=4 if arm=="brief"else 24
                assert draft[:limit]==original[:limit]
                where=next((t for t,(x,y)in enumerate(zip(draft,original))if x!=y),-1)
                if where<0 and draft!=original:where=min(len(draft),len(original))
                scores=score(tok,ref,twin,draft,lines,grams)
                table["trials"].append(dict(**scope,arm=arm,j=j,**scores,same=int(where<0),
                   same_as_original=int(draft==parent[j]),first_difference=where,
                   after=int(where>=24),masked=obs["masked"][n],prefix4=w.stamp(draft[:4]),
                   prefix24=w.stamp(draft[:24]),reference=w.stamp(parent[j])))
    for form in c.FORMS:
        rows=[z for z in table["trials"][-576:]if z["form"]==form]
        stats={}
        for arm in ARMS:
            active=[z for z in rows if z["arm"]==arm]
            assert len(active)==48
            stats[arm]={k:sum(z[k]for z in active)for k in COUNTS}
            table["panels"].append(dict(**key,form=form,arm=arm,**stats[arm]))
        count=lambda arm:stats[arm]["complete"]
        anchor=count("carry")
        wins=[anchor-count(arm)for arm in ("brief","erase","exchange")]
        delta=stats["exchange"]["rival_action"]-stats["carry"]["rival_action"]
        paired={(z["arm"],z["j"],z["d"]):z for z in rows}
        loss=sum(z["tool"]>paired["role",z["j"],z["d"]]["tool"]for z in rows if z["arm"]=="carry")
        ok=wins[0]>=8 and wins[1]>=6 and wins[2]>=8 and delta>=8 and loss<=3
        table["decision"].append(dict(**key,form=form,whole=anchor,brief=wins[0],erase=wins[1],exchange=wins[2],
                                donor=delta,lost=loss,passed=int(ok)))


def emit():
    file=H/"v2books/edition1/alphabet.json"
    assert w.digest(file)==w.ALPHABET
    tok=Tokenizer.from_file(str(file))
    table=defaultdict(list)
    for i in (1,2,3):
        practice=grade.corpus(i)
        for a in ACTORS:measure(table,tok,a,i,practice)
    for k,rows in table.items():
        for j in range(0,len(rows),800):
            report.output("foreplan_%s_%02d.csv"%(k,j//800+1),rows[j:j+800])
    print("FOREPLAN",{k:len(v)for k,v in table.items()})


if __name__=="__main__":emit()
