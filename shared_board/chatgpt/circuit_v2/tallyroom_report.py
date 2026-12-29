"""TALLYROOM. Export only synthetic experiment measurements, digests and exact score contrasts."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import tallyroom_counts as count
from tallyroom_run import c, setup, pin, verify, room, look, sha, targets
import tallyroom_run as live
from report import output


def extract(tag, n, panel, rev, y):
    return dict(**tag,k=n,panel=panel,rev=rev,request=y["query"],before=y["before"] or "none",
                after=y["after"],answer=pin(y["text"]),symbol=pin(count.tidy(y["text"])),
                ended=int(y["ended"]),bad=y["bad"],pieces=len(y["ids"]),
                raw=int(y["attempt"][0]!=3),sent=int(y["ids"][0]!=3),writer=int(y["solo"][0]!=3),
                initial=pin(y["ids"][0]),base=pin(y["solo"][0]),proposal=pin(y["attempt"][0]),
                stamp=pin(y))


def collect(h, i, a):
    d = room(h, i, a)
    cfg = verify(d/"model.json")
    assert cfg["runner"] == sha(Path(live.__file__)) and cfg["cases"] == sha(Path(c.__file__))
    assert (cfg["seed"],cfg["arm"],cfg["deck"]) == (i, a, c.audit(i))
    histories, lines, proof = [], [], {}
    for row in c.deck(i):
        use, j, prior = row[:3]
        tag = dict(seed=i, arm=a, use=use, j=j, prior=prior)
        x,y = [look(d,cfg,row,p) for p in ("exam","repeat")]
        assert x["proof"] == y["proof"] and x["digest"] == y["digest"]
        data = x["proof"]["data"]
        block = [extract(tag,n,"start",-1,v) for n,v in enumerate(data["earlier"])]
        for n, ((p, r, _), name) in enumerate(zip(c.probes(use,j),targets(row),strict=True),4):
            block.append(extract(tag,n,p,r,data["later"][name]))
        histories.append(dict(**tag, case=pin(row), exam=x["digest"], repeat=y["digest"],
                              saved=data["saved"],lines=pin(block),
                              ms=round(1000*x["seconds"]),again=round(1000*y["seconds"])))
        proof[pin(row)] = x["digest"]
        lines.extend(block)
    for p in ("exam", "repeat"):
        assert verify(d/(p+".json")) == proof
    model = dict(**cfg,exam=pin(proof),repeat=pin(proof),histories=pin(histories),lines=pin(lines))
    return model,histories,lines


def report(h, arms):
    data = {k:[] for k in count.RAW}
    for x in arms:
        i,a = x.split("/")
        m,t,s = collect(h,int(i),a)
        data["models"].append(m)
        data["histories"].extend(t)
        data["lines"].extend(s)
    data.update(count.aggregate(**data,
                origins=list(count.rows("origins","worksheet")),answers=list(count.rows("answers","worksheet"))))
    for k, vals in data.items():
        for j in range(0,len(vals),480):
            output(f"tallyroom_{k}_{j//480+1:03d}.csv",vals[j:j+480])
        assert list(count.rows(k,count.STUDY)) == vals,k
    count.verify()


if __name__ == "__main__":
    setup()
    report(Path(sys.argv[1]),sys.argv[2:])
