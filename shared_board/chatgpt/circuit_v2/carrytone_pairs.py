"""Reconstruct CARRYTONE on explicitly keyed twins. Never alter the first run."""
from pathlib import Path
import os
import sys
from time import monotonic
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import carrytone_run as study
from carrytone_run import w,base,ARMS,basis


def twins(rows):
    # The generator iterates one decision, then all contexts, then its
    # opposite. Only the last two suites put opposites next to each other.
    table={}
    for j,r in enumerate(rows):
        assert j==r["row"] and r["y"]in (0,1)
        key=tuple(r[k]for k in ("style","j","n","span"))
        match=table.setdefault(key,{})
        assert r["y"]not in match
        match[r["y"]]=j
    assert len(rows)==304 and len(table)==152
    return sorted((p[0],p[1])for p in table.values())


@torch.no_grad()
def run(h,i,mode):
    assert sys.flags.isolated and not sys.flags.optimize
    assert i in (1,2,3)and h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    assert mode in ("exam","replay")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start=monotonic()
    study.room.wait_disk(h)
    source=h/f"v2carrytone{i}"
    parent=h/f"v2damper{i}"/"replay.json"
    ref=w.read(parent)["proof"]
    cert=w.read(source/"exam.json")["proof"]
    assert cert==w.read(source/"replay.json")["proof"]and cert["files"]==study.scripts()
    assert ref["files"]==study.methods()and cert["parent"]==w.digest(parent)
    cues,rows=study.render(h,i,ref)
    assert w.stamp(rows)==cert["cases"]and w.stamp(cues)==cert["input"]
    assert w.digest(source/"frames.json")==cert["deck"]
    assert rows==w.read(source/"frames.json")
    ids=basis.padded(cues)
    couples=twins(rows)
    reverse=mode=="replay"
    order=[n for pair in (reversed(couples)if reverse else couples)for n in pair]
    assert sorted(order)==list(range(304))
    assert sum(b==a+1 for a,b in couples)==8
    path=h/f"v2carrytonepairs{i}"
    if not reverse:path.mkdir(exist_ok=True)
    proof=dict(seed=i,source=w.digest(source/"replay.json"),twins=w.stamp(couples),
               scorer=w.digest(Path(__file__)),sets={})
    for a in reversed(ARMS)if reverse else ARMS:
        tag="rc_"+a
        net,digest=study.load(h,i,"rc",a,ref)
        original=source/(tag+".json")
        assert w.digest(original)==cert["sets"][tag]
        old=w.read(original)
        raw=net(ids,True)
        assert old["weights"]==digest and old["outputs"]==raw.tolist()
        # Require both the invalid neighbouring analysis and original scores
        # to reproduce. Only the keyed decomposition feeds the decision.
        chk,adjacent=study.rc(net,ids,raw)
        assert old["pair"]==adjacent and old["check"]==chk
        err,signals=study.rc(net,ids[order],raw[order])
        for r in signals:
            j=r["first"]
            r["first"],r["second"]=order[j:j+2]
        signals.sort(key=lambda x:x["first"])
        assert couples==[(x["first"],x["second"])for x in signals]
        assert w.flat(net)==digest
        corrected=dict(weights=digest,source=cert["sets"][tag],check=err,signals=signals)
        proof["sets"][tag]=base.keep(path/(tag+".json"),corrected,reverse)
        print(i,mode,a,len(couples),err,flush=True)
    if reverse:assert proof==w.read(path/"exam.json")["proof"]
    target=path/(mode+".json")
    if target.exists():assert proof==w.read(target)["proof"]
    else:w.write(target,dict(proof=proof,seconds=monotonic()-start))


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
