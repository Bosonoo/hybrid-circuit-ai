"""Independent check of the 15 legacy fits used by the state-exchange study.

First run grover_run.py in fit and check modes in a separate empty root,
then this script on that root. Check the public semantic hashes at every
step of the original series and every published mask at three checkpoints.
Timing, serialized containers and path-dependent provenance may differ.
Runs without network access. Never pass in untrusted checkpoint files.
"""
from collections import Counter
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
import crossgrid_sources as ref
import crossseat_run as cs
import factortable_train as tr
import grover_run as r


def replay(home):
    tr.setup()
    home = tr.access(home)
    ref.anchored()
    obs, masks, ordinary, _ = ref.read_tables()
    fits = {(z["arm"],int(z["seed"])):z for z in ref.rows("grover_fits")}
    snapshots = {ref.key(z):z for z in ref.rows("grover_snapshots")}
    history = {ref.key(z):z for z in ref.rows("grover_series")}
    assert (len(fits),len(snapshots),len(history)) == (15,255,19215)
    totals = Counter()
    start = time.monotonic()
    for (arm,i),target in fits.items():
        d = tr.access(r.site(home,i,arm))
        cfg,net,opt,xs,_ = r.make(i,arm)
        record = r.read(tr.access(d/"fit.json", directory=False))
        stored = r.read(tr.access(d/"check.json", directory=False))
        assert record["config"] == stored["config"] == cfg
        assert stored["original"] == r.sha(d/"fit.json")
        assert stored["replay"] == r.c.seal(record["tape"]) == target["restart"]
        for q,z in stored["exam"].items():
            assert target[q] == str(z)
        curve = record["curve"]
        assert len(curve)==1281
        for j,s in enumerate(curve):
            expected = history[arm,i,j*25]
            assert set(s)==set(expected)-{"arm","seed","elapsed"}
            for k,v in s.items():
                assert str(v)==expected[k], (arm,i,j,k)
            totals["history"]+=1
        for t in r.SAVES:
            p = tr.access(d/f"step{t}.pt",directory=False)
            receipt = r.read(tr.access(p.with_suffix(".json"),directory=False))
            pin = snapshots[arm,i,t]
            assert r.sha(p)==receipt["file"]
            assert receipt["config"]==r.c.seal(cfg)
            assert receipt["curve"]==r.c.seal(curve[:t//25+1])
            assert all(receipt[k]==pin[k] for k in ("config","net","opt","curve"))
            r.restore(d,cfg,net,opt,t)
            totals["snapshot"]+=1
            if t not in ref.STEPS:
                continue
            key = arm,i,t
            def measure(back):
                return cs.measure(net,xs,cfg["model"]=="gru",curve,t,i,arm,back)
            parts,rows = measure(False)
            assert (parts,rows)==measure(True)
            for z in parts:
                assert z["partition"].replace(".","")==masks.pop((key,z["kind"]))
                totals["mask"]+=1
            for z in rows:
                side = key,z["panel"],z["case"]
                assert z["ordinary"]==ordinary[side]
                letters = z["answers"].replace(".","")
                assert letters==obs.pop((*side,z["kind"]))
                totals["symbol"]+=len(letters)
            totals["check"]+=1
        print(arm,i,dict(totals),round(time.monotonic()-start,2),flush=True)
    assert not obs and not masks and totals["check"]==45


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    args=p.parse_args()
    replay(args.work)
