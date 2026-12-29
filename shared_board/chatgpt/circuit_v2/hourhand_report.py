"""HOURHAND. Fixed anonymous readings scored on the actual simulator event records."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import hourhand_counts as audit
from hourhand_cases import NO,ARMS,PANELS,index,case,screen,pin
from hourhand_mask import run,gather,earlier,BITS,setup,rows
from hourhand_marks import RATINGS
from frontrow_report import EVENTS,trial
from pilothouse_report import ask
from report import output


def grade(i,j,n,k,t,r,q,record,c):
    text=t["turns"][k][1]
    x=c
    role,prompt=x["turns"][k]
    assert prompt==text
    negative=role in NO
    mark=record["narrative"]if role=="story"else 0
    label=x["endpoint"]if role=="route"else x["location"]if role=="place"else ""
    strict,loose=ask(label if not negative else None,q)
    correct=(not r["send"])if negative else(r["send"].strip().lower()==label.lower())
    z=q["reply"]
    if role=="story":
        strict=mark
        correct=bool(mark and r["send"]==z["text"])
    delivered=bool(r["voice"]and r["proposals"]and not r["issue"]and not r["timeout"])
    exact=bool(delivered and z["ended"]and r["send"]==r["text"]==z["text"]
          and r["submit"]==int(bool(z["text"]))and r["proposals"]==z["pieces"])
    assert text and q["query"]==pin(text)
    return dict(seed=i,j=j,index=n,key=x["scene"],k=k,role=role,negative=int(negative),cue=pin(text),
        heard=int(r["heard"]==text and r["recognised"]==1),actual=pin(r["send"]),length=len(r["send"]),
        before=q["before"]or "origin",record=pin(r),state=int(r["state"]==z["state"]),parity=int(exact),
        raw=int(q["raw"][0]!=3),proposal=int(q["ids"][0]!=3),invalid=z["attempts"],target=pin(label),
        written=int(delivered and correct and r["submit"]==1-int(negative)),
        ended=int(z["ended"]),language=int(strict if not negative else q["ids"]==q["raw"]==[3]),
        optional=loose,action=r["action"],snapshot=r["snapshot"]or "none",
        **{a:int(r[a])for a in EVENTS})


def interpret(i,p,a,j,y,z,key,bits,rank):
    v=y["proof"]
    task=screen(i,p,j)
    n=index(p,j)
    c=case(i,p,j)
    history=v["history"]
    by_role={role:word for (role,_),word in zip(c["turns"],history,strict=True)}
    answer=by_role["story"]["reply"]
    proper=int(bool(answer["text"] and answer["ended"] and not answer["attempts"]))
    valid=int(proper and all(bits.values()))
    lines=[]
    for k,r in enumerate(v["turns"]):
        q=history[k]
        args=(i,j,n,k,task,r,q,dict(narrative=valid))
        l=grade(*args,c)
        if not (p=="change"and l["role"]=="withdraw"):assert trial(*args)==l
        lines.append(dict(**l,panel=p,arm=a,cmd=q["order"],level=round(1.e6*q["prob"][1]),drives=pin(q["prob"])))
    internal=v["internal"]
    assert 2<=internal["size"]==len(internal["gap"])<=6
    record=dict(seed=i,arm=a,panel=p,j=j,index=n,task=v["task"],logs=pin(lines),count=len(lines),
              snapshot=v["snapshot"],file=v["file"],saved_gain=v["saved_gain"],exam=y["digest"],repeat=z["digest"],
              ms=round(y["seconds"]*1000),again=round(z["seconds"]*1000),reader=pin(history),gates=pin(internal),
              internal=int(min(internal["gap"])>1.e-6),selected=int(by_role["route"]["order"]==2+int(c["scene"]=="far")),
              observed=v["observed"],nonzero=v["nonzero"],maximum=v["maximum"],trace=v["pulse"],
              proper=proper,card=key,rank=rank,narrative=valid,**bits)
    audit.count_one(record,lines)
    return record,lines


def export(h,i):
    reference=run.config(h,i)
    prior=earlier(i)
    records,lines=[],[]
    info={}
    first=None
    for p in PANELS:
        cfg,batch,labels,old,ranks,code,models=gather(h,i,p,registry=reference,previous=prior)
        source,text=RATINGS[i,p]
        parts=text.split()
        assert source==code and len(parts)==len(ranks)
        if first is None:first=models
        assert models==first
        for k,n in ranks.items():
            piece=parts[n-1]
            assert len(piece)==5 and set(piece)<={"0","1"}and k not in prior
            prior[k]=piece
        info[p+"_cards"]=len(parts)
        info[p+"_input"]=source
        info[p+"_grades"]=pin(parts)
        for a in ARMS:
            for j in range(12):
                key=labels[a,j]
                grade_bits="00000"if key=="none"else prior[key]
                bits=dict(zip(BITS,map(int,grade_bits),strict=True))
                r,ll=interpret(i,p,a,j,*batch[a,j],key,bits,ranks.get(key,0))
                records.append(r)
                lines.extend(ll)
    model=dict(seed=i,pack=cfg["pack"],live=cfg["author"],reference=cfg["course"],params=pin(first),
               cfg=pin(cfg),trials=pin(records),lines=pin(lines),**info)
    return dict(models=[model],trials=records,lines=lines)


def report(h):
    data={k:[]for k in audit.RAW}
    for i in (1,2,3):
        if (i,"change")in RATINGS:
            for name,block in export(h,i).items():data[name].extend(block)
    data.update(audit.total(**data))
    for name,block in data.items():
        for j in range(0,len(block),512):output(f"hourhand_{name}_{j//512+1:03d}.csv",block[j:j+512])
        assert block==list(rows(name,"hourhand"))
    audit.verify()


if __name__=="__main__":
    setup()
    report(Path(sys.argv[1]))
