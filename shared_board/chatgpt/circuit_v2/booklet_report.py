"""BOOKLET. Link free outputs with the matched practice overlap controls in LEITMOTIF."""
from pathlib import Path
import json, sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import booklet_counts as counts
from booklet_counts import deck, pin, rows, COURSES, ARMS, BITS, buckets
import leitmotif as audit
from report import output


def replay(d, left, right, seal="digest"):
    def inner(file):
        p = d / file
        assert p.resolve() == p and p.stat().st_size < 32*2**20
        r = json.loads(p.read_bytes())
        assert pin(r["proof"])==r[seal]
        return r["proof"]
    proof = inner(left)
    assert inner(right) == proof
    return proof


def evidence(h,i):
    assert h.is_absolute() and h.is_dir() and h.resolve()==h and i in (1,2,3)
    d=h/"v2proscenium29"/str(i)
    reg = {(r["course"],r["arm"],r["n"]):r for r in rows("records","proscenium") if r["seed"]==i}
    earlier = {(r["course"],r["arm"],r["n"]):r for r in rows("visits","proscenium") if r["seed"]==i}
    turns = buckets([r for r in rows("lines","proscenium") if r["seed"]==i],"course","arm","n")
    tasks = audit.play("direct")
    assert len(reg) == len(earlier) == len(turns) == 384
    cases = deck(i)
    out, versions = [], {}
    for c in COURSES:
        for a in ARMS:
            for n,x in enumerate(cases):
                key = c,a,n
                rec,v,log = reg[key], earlier[key], turns[key]
                base = f"{c}_{a}_{n}_"
                packet = replay(d,base+"exam.json",base+"repeat.json")
                assert pin(packet)==rec["digest"] and pin(log)==rec["logs"] and pin(x)==rec["study"]
                history = packet["value"]["history"]
                assert packet["value"]["facts"]==pin(x)
                versions[key] = (v,history,log)
                for (role,p),entry,m in zip(x["turns"],history,log,strict=True):
                    assert role==m["role"] and pin(p)==m["request"]==entry["query"]
                    assert pin(entry)==m["signature"] and pin(entry["reply"]["text"])==m["response"]
                    if role!="story":continue
                    q=tasks[x["j"]]
                    assert q["ask"]==p and q["start"]==dict(x["turns"])["account"]
                    value=audit.assess(i,dict(reply=entry["reply"]["text"]),q)
                    out.append(dict(seed=i,course=c,arm=a,n=n,j=x["j"],scene=x["scene"],
                                accepted=v["narrative"],complete=v["complete"],source=rec["digest"],**value))
    assert len(out)==288
    return out,versions


def report(h):
    data=[]
    for i in sorted({q["seed"] for q in rows("models","proscenium")}):
        data.extend(evidence(h,i)[0])
    scores=counts.summarize(data)
    for name,block in (("items",data),("scores",scores)):
        for n in range(0,len(block),288):
            output(f"booklet_{name}_{n//288+1:03d}.csv",block[n:n+288])
    counts.verify()


if __name__=="__main__":
    if not sys.flags.isolated or sys.flags.optimize:raise SystemExit("Use python -I -B")
    report(Path(sys.argv[1]))
