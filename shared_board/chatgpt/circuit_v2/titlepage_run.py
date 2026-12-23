"""Frozen TITLEPAGE examiner. Run only after all writers in a seed were rated."""
from pathlib import Path
from time import monotonic
import sys,os
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import titlepage_cell as probes
import titlepage_cases as cases
import chapbook_initial as parent
import chapbook_restore as verified
import dustjacket
from chapbook_train import w
from chapbook_data import unique,raw
from local_headroom import wait_disk

ARMS=parent.examiner.STATES
PARTS=("titlepage_cases","titlepage_cell","titlepage_run","chapbook_initial","chapbook_restore",
       "chapbook_train","chapbook_cell","chapbook_data","chapbook_fiction","chapbook_cases",
       "chapbook_read","dustjacket","incharacter_lesson")


def folder(h,i,a):
    assert i in (1,2,3)and a in ARMS
    return h/f"v2titlepage{i}"/a


def signed(h,i,arm):
    base,course,source,p=parent.paths(h,i)
    assert verified.prepared(h,i)["weights"]==w.PARENTS[i-1]
    reading=dustjacket.folder(h,i)/"result.json"
    assert w.read(reading)==dustjacket.results(h,i)
    meta,_=parent.train.source(base,course,"cpu")
    model=parent.examiner.policy(base,p,meta,"cpu",arm)
    site=p/("author_"+arm)
    stamp=w.read(site/"loaded.json")
    proof=w.read(site/"exam.json")["proof"]
    assert proof==w.read(site/"replay.json")["proof"]
    assert stamp["n"]==12 and stamp["equal"]==[1]*12
    assert stamp["checked"]==w.digest(site/"exam.json")
    if arm=="original":parent.original(model,i,meta,proof,p)
    assert w.flat(model)==stamp["identity"]==proof["net"]
    deck=w.read(course/"branches.json")
    legal=torch.tensor(w.read(base/"queries.json")["legal"],dtype=torch.bool)
    assert len(legal)==4096 and legal[3]
    return model,legal,deck,dict(seed=i,arm=arm,verified=w.digest(site/"loaded.json"),model=proof["net"],
          panels=proof["records"],source=w.digest(course/"branches.json"),reader=w.digest(reading),
          alphabet=meta["alphabet"],code={k:w.digest(Path(__file__).with_name(k+".py"))for k in PARTS})


@torch.no_grad()
def run(h,i,a,phase):
    assert sys.flags.isolated and not sys.flags.optimize and phase in ("exam","replay")
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start=monotonic()
    dest=folder(h,i,a)
    order=list((form,j)for form in cases.stories.FORMS for j in range(12))
    if phase=="replay":
        assert (dest/"exam.json").is_file()
        order.reverse()
    else:dest.mkdir(parents=True,exist_ok=True)
    tok=cases.check(h)
    model,legal,deck,head=signed(h,i,a)
    head["receipts"]={}
    for n,(form,j)in enumerate(order,1):
        wait_disk(h)
        data=probes.run(model,tok,legal,form,j,False)
        for q in data["rows"]:
            assert q["query"]==w.stamp(deck[form][q["d"]][j])
        key=f"{form}_{j}.json"
        f=dest/key
        if phase=="replay":assert f.is_file()
        head["receipts"][key]=unique(f,raw(data))
        if n in (1,6,12,18,24):print(i,a,phase,n,round(monotonic()-start,2),flush=True)
    assert w.flat(model)==head["model"]
    if phase=="replay":assert head==w.read(dest/"exam.json")["proof"]
    f=dest/(phase+".json")
    if f.exists():assert w.read(f)["proof"]==head
    else:unique(f,raw(dict(proof=head,seconds=monotonic()-start)))
    print("verified",i,a,phase,w.stamp(head),flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),*sys.argv[3:])
