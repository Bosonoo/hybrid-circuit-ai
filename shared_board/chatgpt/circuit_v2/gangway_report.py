"""Verify simulator replay and reduce optical trials to de-identified paired grades."""
from pathlib import Path
import sys,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from gangway_mask import gather,folder,sha,setup,pin,cases,ROOT,rows,BITS
from gangway_marks import RATINGS
from frontrow_report import trial,fingerprint_arrays
from gangway_run import leaf
import gangway_counts as public
from report import output


def export(h,i):
    d=folder(h,i)
    cfg,parts,old,keys,ranks,digest=gather(h,i)
    if ranks:
        check,marks=RATINGS[i]
        assert check==digest
        answers=marks.split()
        assert len(answers)==len(ranks)and all(len(w)==5 and set(w)<={"0","1"}for w in answers)
    else:answers=[]
    trials=[];lines=[]
    for j,(n,(a,b),key)in enumerate(zip(cases.optical(),parts,keys,strict=True)):
        x=cases.deck(i)[n]
        rank=ranks.get(key,0)
        bits="00000"if key=="none"else answers[rank-1]if rank else old[key]
        data=a["proof"]
        history=data["history"]
        assert len(history)==len(x["turns"])and data["task"]==pin(cases.task(i,n))
        assert all(r["reply"]["state"]==s["before"]for r,s in zip(history,history[1:]))
        role={r:q for (r,_),q in zip(x["turns"],history,strict=True)}
        story=role["story"]["reply"]
        proper=int(bool(story["text"]and story["ended"]and not story["attempts"]))
        narrative=int(proper and bits=="11111")
        task=cases.task(i,n)
        log=[trial(i,j,n,k,task,rec,history[k],dict(narrative=narrative))for k,rec in enumerate(data["turns"])]
        lines.extend(log)
        path=d/f"keys{j}.npz"
        snapshot=stored="none"
        if path.exists():
            assert path.resolve()==path
            with np.load(path,allow_pickle=False)as f:snapshot=fingerprint_arrays({k:f[k]for k in f.files})
            stored=sha(path)
        scores=data["internal"]
        assert 2<=scores["size"]==len(scores["gap"])<=6
        trials.append(dict(seed=i,j=j,index=n,task=data["task"],logs=pin(log),count=len(log),snapshot=snapshot,
            file=stored,exam=a["stamp"],repeat=sha(leaf(d,j,"repeat")),
            ms=round(a["seconds"]*1000),again=round(b["seconds"]*1000),reader=pin(history),
            gates=pin(scores),internal=int(min(scores["gap"])>1.e-6),selected=int(role["route"]["order"]==2+int(x["scene"]=="far")),
            observed=data["observed"],nonzero=data["nonzero"],maximum=data["maximum"],trace=data["pulse"],
            proper=proper,card=key,rank=rank,narrative=narrative,**dict(zip(BITS,map(int,bits),strict=True))))
    ref=[r for r in rows("visits","frontrow")if r["seed"]==i]
    model=dict(seed=i,pack=cfg["pack"],live=cfg["author"],n=cfg["n"],cfg=pin(cfg),code=cfg["script"],
               control=pin(ref),baseline=cfg["baseline"],neutral=sha(leaf(d,0,"neutral")),
               trials=pin(trials),new=len(ranks),cards=digest,ratings=pin(answers))
    return dict(models=[model],trials=trials,lines=lines)


def report(h):
    setup()
    table={k:[]for k in public.RAW}
    for i in (1,2,3):
        if not (h/ROOT/str(i)/"repeat_0.json").is_file():continue
        for k,v in export(h,i).items():table[k].extend(v)
    table.update(public.total(**table))
    for k,v in table.items():
        output(f"gangway_{k}_001.csv",v)
        assert list(rows(k,"gangway"))==v,k
    public.verify()


if __name__=="__main__":report(Path(sys.argv[1]))
