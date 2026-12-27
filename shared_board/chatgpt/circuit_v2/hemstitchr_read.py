"""HEMSTITCHR. Reuse the original paired tests with one extra held panel each way."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import hemstitchr as train
import hemstitchr_counts as score
import hemstitch_read as previous
from hemstitchr import data,c,h,torch,base,sha,digest,read,save,wire
from hemstitch_read import B
FIELDS="kind seed arm panel j exact sham single zero route quiet tie different gap_ppb".split()


def signature():
    return {**previous.params(),**train.code(),
            "hemstitchr_read":sha(Path(__file__)),"hemstitchr_counts":sha(Path(score.__file__))}


def run(net,s,i,a,kind,reverse):
    samples=data.deck(i)
    assert c.pin(samples)==train.PINS[i-1][0]
    result=[]
    for panel in (data.VIEWS[::-1]if reverse else data.VIEWS):
        records=samples[panel]
        order=range(0,len(records),B)
        for j in (reversed(order)if reverse else order):
            group=records[j:j+B]
            for v in previous.paired(net,s,group,j,panel):
                row=dict(kind=kind,seed=i,arm=a,**v)
                assert list(row)==FIELDS
                result.append(row)
    return sorted(result,key=lambda v:(v["panel"],v["j"]))


@torch.no_grad()
def exam(home,out,i,phase):
    start=time.monotonic()
    train.guard(out,start)
    core,s=base.setup(home,i)
    for kind in data.KINDS:
        for a in c.ARMS:
            d=train.folder(out,i,a,kind)
            net,snapshot=train.obtain(s,out,i,a,kind)
            proof=dict(seed=i,arm=a,kind=kind,source=signature(),model=snapshot["model"]["file"],
                       fit=sha(d/"fit.json"),state=digest(net.state_dict()),deck=train.PINS[i-1][0])
            path=d/(phase+".json")
            if path.exists():
                assert read(path)["proof"]==proof
                continue
            tick=time.monotonic()
            rows=run(net,s,i,a,kind,phase=="repeat")
            evidence=score.proof(rows)
            assert digest(net.state_dict())==proof["state"]and wire.flat(core)==wire.PARENTS[i-1]
            if phase=="repeat":
                first=read(d/"exam.json")
                assert first["proof"]==proof and first["evidence"]==evidence
                rows=[]
            elapsed=time.monotonic()-tick
            train.guard(out,start)
            save(path,dict(proof=proof,evidence=evidence,seconds=elapsed,items=rows))
            print("HEMSTITCHR",phase,i,kind,a,evidence[:16],round(elapsed,1),flush=True)
    train.guard(out,start)


def grade(out):
    rows=[]
    runs=[]
    for i in range(1,4):
        for kind in data.KINDS:
            for a in c.ARMS:
                d=train.folder(out,i,a,kind)
                pre,fit,exam,twin=[read(d/f"{stage}.json")for stage in ("pre","fit","exam","repeat")]
                raw=exam["items"]
                ordered=[{k:r[k]for k in FIELDS}for r in raw]
                assert ordered==raw and exam["evidence"]==twin["evidence"]==score.proof(ordered)
                assert exam["proof"]==twin["proof"]and exam["proof"]["source"]==signature()
                proof=exam["proof"]
                assert pre["cfg"]==fit["cfg"] and fit["cfg"]["code"]==train.code()
                assert fit["from_step"]==100 and pre["pilot"]==fit["pilot"]
                assert proof["fit"]==sha(d/"fit.json")and pre["model"]["file"]==sha(d/"step100.pt")
                assert proof["model"]==fit["model"]["file"]==sha(d/"step1024.pt")
                assert proof["state"]==fit["model"]["model"] and proof["deck"]==train.PINS[i-1][0]
                cfg=pre["cfg"]["original"]
                rows.extend(ordered)
                runs.append(dict(seed=i,kind=kind,arm=a,deck=proof["deck"],prior=cfg["prior"],
                           count=cfg["count"],learned=cfg["learned"],first=cfg["first"],lessons=cfg["lessons"],
                           labels=fit["cfg"]["extra"],resumed=pre["pilot"],final=proof["model"],
                           source=c.pin(proof["source"]),preview=round(pre["seconds"],3),
                           fit=round(fit["seconds"],3),exam=round(exam["seconds"],3),
                           repeat=round(twin["seconds"],3),evidence=exam["evidence"]))
    score.save(rows,runs)
    score.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    home,out=map(Path,sys.argv[1:3])
    phase=sys.argv[3]
    if phase=="grade":grade(out)
    else:
        assert phase in ("exam","repeat")
        for k in sys.argv[4:]:exam(home,out,int(k),phase)
