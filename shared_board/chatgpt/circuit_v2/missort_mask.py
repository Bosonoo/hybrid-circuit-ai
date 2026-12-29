"""MISSORT. Mask only new stories after verifying all original controls and repeats."""
from pathlib import Path
import json, sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import missort_run as run
from gangway_mask import card, BITS
from missort_run import folders,pin,sha,read,setup,ARMS,deck
from loom_counts import rows


def known(i):
    preferred={}
    register={}
    for r in rows("records","intermission"):
        if r["seed"]!=i:continue
        if r["arm"]=="coupled":register[r["n"]]=r["digest"]
        if r["signature"]=="none":continue
        grade="".join(str(r[k]) for k in BITS)
        assert preferred.setdefault(r["signature"],grade)==grade
    assert set(register)==set(range(144))
    return preferred,register


def gather(h,i,write=False):
    d=folders(h,i)
    cfg=run.config(h,i)
    assert read(d/"ready.json")==run.ready(h,d,cfg)
    old,checks=known(i)
    fresh,labels,batch={},{},{}
    for n,scene in enumerate(deck(i)):
        x,y=[run.verify(h,d,cfg,n,phase) for phase in ("exam","repeat")]
        assert x["proof"]==y["proof"] and checks[n]==x["proof"]["parent"]
        record=x["proof"]["record"]
        for a in ARMS:
            data=record["conditions"][a]
            batch[a,n]=data,x["digest"],round(1000*x["seconds"]),round(1000*y["seconds"]),record["run"],record["shared"]
            key = "none"
            for (role, _), entry in zip(scene["turns"], data["history"], strict=True):
                text = entry["reply"]["text"]
                if role != "story" or not text: continue
                item = card("pagedirect"+str(scene["j"]//12), scene["j"], text)
                key = pin(item)
                if key not in old:
                    assert fresh.setdefault(key, item) == item
            labels[a,n] = key
    order = sorted(fresh, key=lambda q: pin((i, "missort", q)))
    ranks = {key:j for j,key in enumerate(order, 1)}
    raw = "".join(json.dumps(dict(id=ranks[k], **fresh[k]), ensure_ascii=False)+"\n" for k in order).encode("utf8")
    dest = d/"cards.jsonl"
    assert dest.resolve() == dest
    if write and not dest.exists():
        with dest.open("xb") as f: f.write(raw)
    assert dest.read_bytes() == raw
    signature = sha(dest)
    print("MISSORT cards", i, len(order), signature, flush=True)
    return cfg, batch, labels, old, ranks, signature


if __name__ == "__main__":
    setup()
    for n in sys.argv[2:]:
        gather(Path(sys.argv[1]), int(n), True)
