"""WORKSHEET. Verify independent answers, then mask and deduplicate whole explanations."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import worksheet_run as trial
import worksheet_counts as c
from worksheet_run import fit,folder,pin,sha,setup,verify,room,exam,ARMS


def checked(h,i,a):
    assert c.ARMS==ARMS and c.audit()==fit.STAMP==c.STAMP
    d=room(h,i,a)
    cfg=verify(d/"model.json")
    assert cfg["runner"]==sha(Path(trial.__file__))and cfg["deck"]==fit.STAMP
    assert cfg["seed"]==i and cfg["arm"]==a
    root=fit.workspace(h,i,a if a!="parent"else "balanced")
    stamp=verify(root/"check.json")
    assert cfg["training"]==pin(stamp["cfg"])and stamp["cfg"]["training"]==fit.code()
    source=stamp["cfg"]["source"]
    assert cfg["original"]==source["parent"]and source["seed"]==i
    assert (cfg["original"]==cfg["model"])==(a=="parent")
    if a=="parent":
        assert cfg["fit"]==source["pack"]
    else:
        assert cfg["fit"]==sha(root/"step640.pt") and verify(root/"device.json")["proof"]==pin(stamp)
    data=[]
    summary={}
    for row in exam.trials():
        assert trial.prompts(row)==c.fields(row)
        z,y=[trial.look(d,cfg,row,k)for k in ("exam","repeat")]
        assert z["proof"]==y["proof"]and y["digest"]==z["digest"]
        summary["/".join(map(str,trial.which(row)))]=z["digest"]
        data.append((row,z,y))
    for k in ("exam","repeat"):
        assert verify(d/(k+".json"))==summary
    return cfg,pin(summary),data


def card(r,data):
    block=data["log"]
    answer=block["tell"]["text"]
    if not answer.strip():return None
    return dict(account=r["questions"][0],prior=block["silent"]["text"],
                question=r["tell"],answer=answer)


def gather(h,i,arms,write=False):
    assert tuple(arms)==ARMS[:len(arms)]
    library={}
    details={}
    identifiers={}
    for a in arms:
        cfg,stamp,data=checked(h,i,a)
        details[a]=cfg,stamp,data
        for r,x,_ in data:
            if r["panel"]!="both":continue
            entry=card(r,x["proof"]["data"])
            key="none"
            if entry is not None:
                key=pin(entry)
                assert library.setdefault(key,entry)==entry
            identifiers[a,r["j"],r["rev"]]=key
    assert len(identifiers)==len(arms)*24
    order=sorted(library,key=lambda k:pin((k,"worksheet",i)))
    ranked={key:n for n,key in enumerate(order,1)}
    content="".join(json.dumps(dict(id=ranked[k],**library[k]),ensure_ascii=True)+"\n" for k in order).encode()
    target=folder(h,i)/f"mask_{len(arms)}.jsonl"
    assert target.resolve()==target
    if write and not target.exists():
        with target.open("xb")as f:f.write(content)
    assert content==target.read_bytes()
    print("WORKSHEET",i,"blind",len(ranked),sha(target),flush=True)
    return details,identifiers,ranked,sha(target)


if __name__=="__main__":
    setup()
    gather(Path(sys.argv[1]),int(sys.argv[2]),ARMS[:int(sys.argv[3])],True)
