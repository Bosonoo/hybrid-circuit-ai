"""PILOTHOUSE. Electrical intention, proposed key and actual visible key are separate evidence."""
from pathlib import Path
import sys,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pilotdesk_run import proof,code,folder,sha,pin,setup,read,validated,cases
from pilothouse_run import validated as original
from pilothouse_pack import ROOT
from pilothouse_report import ask
from reed_run import fingerprint_arrays
from report import output
import pilotdesk_counts as public
from loom_counts import rows

EVENTS=("ticks","moved","above","nonzero","press","applied","wrong","missed","pending","double","late",
        "early","typed","submit","up","issue","bad","proposals","timeout","voice","retries","dropped")


def trial(i,j,k,t,r,q,label):
    text=t["turns"][k][1]
    negative=k<len(t["turns"])-1
    strict,loose=ask(label if not negative else None,q)
    correct=(not r["send"])if negative else(r["send"].strip().lower()==label.lower())
    z=q["reply"]
    delivered=bool(r["voice"]and r["proposals"]and not r["issue"]and not r["timeout"])
    exact=bool(delivered and z["ended"]and r["send"]==r["text"]==z["text"]
          and r["submit"]==int(bool(z["text"]))and r["proposals"]==z["pieces"])
    assert text and q["query"]==pin(text)
    return dict(seed=i,j=j,index=t["index"],key=t["panel"],k=k,negative=int(negative),cue=pin(text),
        heard=int(r["heard"]==text and r["recognised"]==1),actual=pin(r["send"]),length=len(r["send"]),
        before=q["before"]or "origin",record=pin(r),state=int(r["state"]==z["state"]),parity=int(exact),
        raw=int(q["raw"][0]!=3),proposal=int(q["ids"][0]!=3),invalid=z["attempts"],target=pin(label),
        written=int(delivered and correct and r["submit"]==1-int(negative)),
        ended=int(z["ended"]),language=int(strict if not negative else q["ids"]==q["raw"]==[3]),
        optional=loose,action=r["action"],snapshot=r["snapshot"]or "none",
        **{a:int(r[a])for a in EVENTS})


def export(h,i):
    d=folder(h,i);head=proof(h,i)
    assert sha(d/"desk.pt")==head["sha"]
    records=validated(h,i)
    ref=original(h,i,"joint")[0]["route"]
    board=cases.routes()
    checks=read(d/"optical.json")
    assert checks["model"]==read(d/"speech.json")["models"]["joint"]
    items=[];visits=[]
    for j,((result,a,b),task)in enumerate(zip(records,cases.pictures(),strict=True)):
        n=task["index"];name=task["panel"];q=ref[n]
        lines=q["context"]+q["forks"][name]
        assert result["control"]==[x["reply"]for x in lines]
        verify=board[n]["correct"][cases.TASKS.index(name)]
        snap=d/f"checkpoint{j}.npz"
        digest=mark="none"
        if snap.exists():
            assert snap.resolve()==snap
            with np.load(snap,allow_pickle=False)as f:
                mark=fingerprint_arrays({k:f[k]for k in f.files})
            digest=sha(snap)
        assert 1<=len(result["turns"])<=len(lines)
        group=[trial(i,j,k,task,x,lines[k],verify)for k,x in enumerate(result["turns"])]
        items.extend(group)
        visits.append(dict(seed=i,j=j,index=n,key=name,task=pin(task),outcome=pin(result),
             file=digest,checkout=mark,records=pin(group),exam_ms=round(1000*a),repeat_ms=round(1000*b)))
    entry=dict(seed=i,n=head["cfg"]["n"],pack=head["sha"],scripts=pin(code()),
               controls=checks["controls"],live=checks["model"],reference=pin(ref),receipt=pin(visits))
    return dict(models=[entry],attempts=visits,lines=items)


def report(h):
    table={k:[]for k in public.RAW}
    for i in (1,2,3):
        if not (h/ROOT/str(i)/"visit0_repeat.json").exists():continue
        for k,v in export(h,i).items():table[k].extend(v)
    assert table["models"]
    table.update(public.total(**table))
    for k,v in table.items():
        for j in range(0,len(v),576):
            output(f"pilotdesk_{k}_{j//576+1:03d}.csv",v[j:j+576])
        assert list(rows(k,"pilotdesk"))==v,k
    public.verify()


if __name__=="__main__":
    setup()
    report(Path(sys.argv[1]))
