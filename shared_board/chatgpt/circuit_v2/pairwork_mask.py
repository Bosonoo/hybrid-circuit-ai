"""PAIRWORK. Verify both traversals. Carry forward the exact grades of identical answers."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pairwork_run as trial
import worksheet_counts as c
from pairwork_run import fit, folder, pin, sha, setup, verify, room, exam, ARMS
from worksheet_mask import card


def checked(h,i,a):
    assert c.audit()==fit.STAMP==c.STAMP
    d=room(h,i,a)
    cfg=verify(d/"model.json")
    assert cfg["runner"]==sha(Path(trial.__file__)) and cfg["deck"]==fit.STAMP
    assert cfg["seed"]==i and cfg["arm"]==a
    root=fit.workspace(h,i,a)
    check=verify(root/"check.json")
    assert cfg["training"]==pin(check["cfg"]) and check["cfg"]["training"]==fit.code()
    assert cfg["original"]==check["cfg"]["parent"] and cfg["original"]!=cfg["model"]
    assert cfg["fit"]==sha(root/"step640.pt")
    assert cfg["model"]==verify(root/"fit.json")["author"]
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


def earlier(i):
    scores={}
    for r in c.rows("answers","worksheet"):
        if r["seed"]==i and r["kind"]=="tell" and r["card"]!="none":
            assert scores.setdefault(r["card"],r["mask"])==r["mask"]
    return scores


def gather(h,i,write=False):
    old=earlier(i)
    assert any(r["seed"]==i and r["arm"]=="balanced" for r in c.rows("origins","worksheet"))
    library={}
    details={}
    identifiers={}
    for a in ARMS:
        cfg,stamp,data=checked(h,i,a)
        details[a]=cfg,stamp,data
        for r,x,_ in data:
            if r["panel"]!="both": continue
            entry=card(r,x["proof"]["data"])
            key="none"
            if entry is not None:
                key=pin(entry)
                if key not in old:
                    assert library.setdefault(key,entry)==entry
            identifiers[a,r["j"],r["rev"]]=key
    assert len(identifiers)==48
    order=sorted(library,key=lambda k:pin((k,"pairwork",i)))
    ranked={key:n for n,key in enumerate(order,1)}
    content="".join(json.dumps(dict(id=ranked[k],**library[k]),ensure_ascii=True)+"\n" for k in order).encode()
    target=folder(h,i)/"mask.jsonl"
    assert target.resolve()==target
    if write and not target.exists():
        with target.open("xb")as f:f.write(content)
    assert content==target.read_bytes()
    print("PAIRWORK",i,"blind",len(ranked),sha(target),flush=True)
    return details,identifiers,ranked,sha(target),old


if __name__=="__main__":
    setup()
    gather(Path(sys.argv[1]),int(sys.argv[2]),True)
