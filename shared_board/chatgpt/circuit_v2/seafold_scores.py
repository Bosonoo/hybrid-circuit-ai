"""Reconcile SEAFOLD package fingerprints and replayed runs without releasing examples."""
from pathlib import Path
from collections import defaultdict
from statistics import median
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import seafold_verify as check
from seafold_verify import w,policy


def emit():
    assert not sys.flags.optimize
    h=report.DATA.resolve()
    data=defaultdict(list)
    def load(p):
        return report.read(p.relative_to(h))
    for manifest in sorted(h.glob("v2seafold*/manifest.json")):
        p=manifest.parent
        assert p.resolve()==p and re.fullmatch("v2seafold[a-z0-9]{1,34}",p.name)
        cfg=load(manifest)
        seed=cfg["seed"]
        seal=w.digest(manifest)
        assert seed in (1,2,3) and cfg["alphabet"]==w.ALPHABET
        assert cfg["weights"]in ("random",w.PARENTS[seed-1])
        assert cfg["plan"]==w.PLAN and cfg["probes"]==w.PROBES
        assert set(cfg["data"])=={"queries.json","supervision.i16","aligned.i16","shuffled.i16"}
        for name,s in cfg["data"].items():
            assert w.digest(p/name)==check.word(s)
        assert len(cfg["source"])==17
        for sig in cfg["source"].values():
            check.word(sig)
        profile="fresh" if cfg["weights"]=="random" else "trained"
        key=dict(batch=len(data["sets"])+1,seed=seed,origin=profile)
        archive=p.with_suffix(".tar")
        size=archive.stat().st_size if archive.is_file() else 0
        data["sets"].append(dict(**key,manifest=seal,archive_size=size,
             packet=w.digest(archive) if size else "",files=22+int(profile=="trained"),
             modules=w.stamp(cfg["source"]),method=cfg["plan"],tests=cfg["probes"],
             examples=cfg["data"]["aligned.i16"],control=cfg["data"]["shuffled.i16"],
             supervision=cfg["data"]["supervision.i16"],queries=cfg["data"]["queries.json"]))
        arms={}
        for mode in ("timing","course"):
            for arm in ("frozen","aligned","shuffled"):
                q=p/(mode+"_"+arm)
                if not q.is_dir():
                    continue
                label=dict(**key,mode=mode,arm=arm)
                train=arm!="frozen"
                pieces=list(policy.EXAM[:1] if mode=="timing" else policy.EXAM)
                logged=[q/policy.part(a) for a in pieces if (q/policy.part(a)).is_file()]
                seen={n:int((q/(n+".json")).is_file()) for n in ("pre","fit","exam","replay")}
                data["attempts"].append(dict(**label,panels=len(logged),**seen))
                if not seen["replay"]:
                    continue
                device=load(q/"pre.json")["method"]["device"] if train else load(p/"hardware.json")["device"]
                assert device in ("cpu","cuda")
                v=check.verify(h,p,arm,mode,device,load)
                fields=v["verified"]
                assert fields["seed"]==seed and fields["setup"]==seal
                for k in ("source","words","clock","proof"):
                    check.word(fields[k])
                run=dict(key)
                run.update(fields)
                run.update(panels=len(logged),raw_exam=w.digest(q/"exam.json"),raw_repeat=w.digest(q/"replay.json"))
                if train:
                    a,b=[load(q/(n+".json")) for n in ("pre","fit")]
                    assert a["method"]["parent"]==fields["source"]
                    assert a["method"]["serial"]==int(device=="cpu")
                    assert re.fullmatch(r"[0-9][0-9a-zA-Z.+_-]{2,55}",a["method"]["framework"])
                    run.update(split=a["saved"],peak_bytes=check.sane(max(a["peak"],b["peak"])),
                       backend=a["method"]["framework"],checkpoint=a["checkpoint"],anchor=a["anchor"],
                       original=check.word(a["method"]["original"]),immutable=check.word(a["method"]["immutable"]),
                       median=median(b["seconds"]),iterations=len(a["updates"])+len(b["updates"]))
                    for phase,trial in (("pre",a),("fit",b)):
                        for row,t in zip(trial["updates"],trial["seconds"],strict=True):
                            data["steps"].append(dict(**label,phase=phase,seconds=t,
                                **{k:row[k] for k in ("step","words","loss","norm","exact")}))
                data["runs"].append(run)
                if mode=="course":
                    arms[arm]=v
                    for t in ("items","controls","summary"):
                        data[t].extend(dict(**label,**r) for r in v[t])
                else:
                    raw=load(logged[0])
                    for cat in ("sample","job"):
                        block=raw[cat]
                        lengths=[sum(x>=0 for x in y) for y in block["ids"]]
                        data["pilot"].append(dict(**label,branch=cat,n=len(lengths),terms=sum(lengths),
                            ended=sum(3 in y for y in block["ids"]),blocked=sum(block["bad"]),
                            start=block["start"],end=block["end"],panels=w.digest(logged[0])))
        if len(arms)==3:
            assert len({u["verified"]["hardware"] for u in arms.values()})==1
            data["comparison"].extend(dict(**key,**row)for row in check.grade.compare(arms))
    for k,rows in data.items():
        for j in range(0,len(rows),800):
            name="seafold_%s_%02d.csv"%(k,1+j//800)
            report.output(name,rows[j:j+800])
            assert (report.HERE/"metrics"/name).stat().st_size<950000
    print("SEAFOLD",len(data["sets"]),len(data["attempts"]),len(data["runs"]),len(data["steps"]),len(data["items"]))


if __name__=="__main__":
    emit()
