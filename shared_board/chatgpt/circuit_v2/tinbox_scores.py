"""TINBOX. Eligible teachers, restart verification and regrading from private replies."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from education_scores import indexed,has,w
import tinbox_run as r
from test_tinbox_public import assess


def collect(t,review,audit,tokenizer,i,local):
    path=Path(f"v2tinbox{i}")/local
    if not has(path/"exam.json"):return
    doc,trial=indexed(path/"exam.json")
    proof=doc["proof"]
    a,n=proof["arm"],proof["step"]
    assert proof["seed"]==i and r.directory(report.DATA,i,a,n)==report.DATA/path
    assert proof["code"]==r.codes() and proof["fixture"]==review["fixture"]==r.DECK
    assert proof["review"]==audit
    tag=dict(seed=i,arm=a,step=n)
    ready=int(has(path/"repeat.json"))
    t["attempts"].append(dict(**tag,replayed=ready,exam=trial,elapsed=doc["seconds"]))
    if not ready:return
    again,rep=indexed(path/"repeat.json")
    assert again["proof"]==proof
    base=Path(f"v2blueleaf{i}")
    rec=base/a/f"record{proof['window']}.json"if n else base/"calibration.json"
    teacher,receipt=indexed(rec)
    assert teacher["writer"]==proof["writer"] and receipt==proof["source"]
    if n:
        assert teacher["step"]==n and teacher["window"]==proof["window"] and teacher["eval"]
    answers,raw=indexed(path/"tapes.json")
    assert raw==proof["answers"]and w.stamp(answers)==proof["order"]
    states={}
    for k in range(2):
        file=report.DATA/path/f"mid{k}.pt"
        state=r.torch.load(file,map_location="cpu",weights_only=True)
        assert state.shape==(12,28197)and r.torch.isfinite(state).all()
        assert r.freeze(state)==proof["states"][str(k)]==answers[str(k)]["lead"][-1]["end"]
        states[f"state{k}"]=proof["states"][str(k)]
        states[f"file{k}"]=w.digest(file)
    mask,query=indexed(Path(f"v2seafoldcourse{i}")/"queries.json")
    rows,pieces=r.grade(answers,tokenizer,r.torch.tensor(mask["legal"],dtype=r.torch.bool))
    assert rows==proof["items"]and pieces==proof["parts"]and r.summary(rows)==proof["summaries"]
    t["visits"].extend(dict(**tag,**v)for v in rows)
    t["turns"].extend(dict(**tag,**v)for v in pieces)
    t["runs"].append(dict(**tag,**proof["summaries"],**states,source=receipt,trial=trial,again=rep,
        elapsed=doc["seconds"],replay=again["seconds"],mask=query,code=w.stamp(proof["code"]),**{
        k:proof[k]for k in ("window","writer","review","fixture","answers","order","version","ticks")}))


def emit():
    r.torch.set_num_threads(1)
    review,audit=indexed(Path("v2tinbox/review.json"))
    assert review["fixture"]==r.c.audit()==r.DECK and review["code"]==r.codes()["tinbox_cases"]
    t=defaultdict(list)
    t["audit"]=[dict(**s,review=audit,fixture=r.DECK,code=review["code"],
                     prompts=review["prompts"],questions=review["questions"])for s in review["sources"]]
    tok=r.Tokenizer.from_file(str(report.DATA/"v2books/edition1/alphabet.json"))
    for i in (1,2,3):
        for d in sorted((report.DATA/f"v2tinbox{i}").glob("*")):
            if d.is_dir():collect(t,review,audit,tok,i,d.name)
    assess(t)
    for k,rows in t.items():
        for j in range(0,len(rows),700):
            report.output("tinbox_%s_%03d.csv"%(k,1+j//700),rows[j:j+700])
    print("TINBOX",len(t["attempts"]),len(t["runs"]),len(t["visits"]))
