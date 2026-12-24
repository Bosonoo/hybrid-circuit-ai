"""SOURCEVIEWR. Verify changed curriculum and separate source choice from locating a word."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import sourceview_scores as prior
from sourceview_scores import grade,panels,report,stamp,HERE,NAMES,ASK


def digest(path):return report.FILES[path.as_posix()]


def lessons(t,i,prefix):
    # Capture both phases of every completed exercise independently.
    for j in range(8):
        files=[prefix/f"{a}_{j}.json"for a in ("collect","verify")]
        if not (report.DATA/files[0]).exists():continue
        a=report.read(files[0])
        data=a["proof"]
        values=report.DATA/prefix/f"lesson{j}.f32"
        assert sha256(values.read_bytes()).hexdigest()==data["file"]
        b=report.read(files[1])if (report.DATA/files[1]).exists()else None
        if b:assert b["proof"]==data
        assert len(data["valid"])==12
        record=data["written"]
        t["practice"].append(dict(seed=i,j=j,assigned=12,named=sum(data["valid"]),ended=record["ended"],
             pieces=record["pieces"],blocked=record["blocked"],versions=len(data["context"]),
             stream=data["stream"],generated=record["sequence"],initial=record["initial"],final=record["final"],
             hello=data["hello"]["sequence"],matrix=data["file"],collect=digest(files[0]),
             again=digest(files[1])if b else "",seconds=a["seconds"],second=b["seconds"]if b else -1))
        for k in range(8):
            view=data["views"][str(k)]
            assert len(view["missing"])==12
            for sample in (0,1):
                bits=view["missing"][sample::2]
                named=data["valid"][sample::2]
                assert all(m or v for m,v in zip(bits,named,strict=True))
                t["experience"].append(dict(seed=i,j=j,sample=sample,delay=k//4,request=k%4,
                      assigned=6,named=sum(named),failed=sum(bits),useful=6-sum(bits),
                      contact=view["receipt"]["contact"],emitted=view["receipt"]["sequence"]))
    if not (report.DATA/prefix/"verify.json").exists():return False
    a,b=[report.read(prefix/(k+".json"))for k in ("collect","verify")]
    proof=a["proof"]
    assert proof==b["proof"]and proof["seed"]==i
    assert all(sha256((HERE/(k+".py")).read_bytes()).hexdigest()==v for k,v in proof["files"].items())
    for j in range(8):
        expect=proof["parts"][str(j)]
        for tag in ("collect","verify"):
            assert report.read(prefix/f"{tag}_{j}.json")["proof"]==expect
    t["generation"].append(dict(seed=i,ticks=proof["ticks"],inputs=proof["visits"],net=proof["parent"]["net"],
             complete=digest(prefix/"collect.json"),repeat=digest(prefix/"verify.json"),
             seconds=a["seconds"],again=b["seconds"]))
    return True


def crossed(t,i,other,dest,group):
    present=dest/group
    old=other/group
    tasks=panels(group)
    earlier=report.read(old/"exam.json")["proof"]
    proof=report.read(present/"exam.json")["proof"]
    assert proof["control"]==digest(old/"exam.json")
    assert earlier==report.read(old/"replay.json")["proof"]
    assert all(earlier[k]==proof[k]for k in ("panel","seed","policy","source","recheck"))
    def index(data):
        return {(z["j"],z["delay"],z["question"],z["mode"]):z for z in data["scores"]
               if z["panel"]==group and z["seed"]==i}
    prev=defaultdict(list)
    for j in range(4):
        before=report.read(old/f"case{j}.json")
        assert digest(old/f"case{j}.json")==earlier["cases"][str(j)]
        now=report.read(present/f"case{j}.json")
        assert now["draft"]==before["draft"]and now["rows"].keys()==before["rows"].keys()
        for key,row in now["rows"].items():
            x=before["rows"][key]
            assert all(x[k]==row[k]for k in ("current","before","visible","heard","start","confidence"))
            assert all(x["replies"][k]==row["replies"][k]for k in ("report","free"))
        grade(prev,dict(seed=i,panel=group,j=j),tasks[j],before["draft"],before["rows"])
    pre=index(prev)
    new=index(t)
    assert set(pre)==set(new)
    for j,delay,q,m in sorted(new):
        if m not in ("seek","risk","gru"):continue
        key=j,delay,q
        last=pre[(*key,m)]
        current=new[(*key,m)]
        mixed=pre[(*key,"always")]if current["access"]else current
        assert last["before"]==current["before"]==mixed["before"]
        if current["access"]:assert mixed["access"]
        t["cross"].append(dict(seed=i,panel=group,j=j,delay=delay,question=q,mode=m,
             checked=digest(old/"exam.json"),proof=digest(old/"replay.json"),
             access_old=last["access"],access=current["access"],original=last["right"],
             previous_lens=mixed["right"],revised=current["right"],
             picked_before=mixed["focus"],picked_now=current["focus"],
             changed=int(current["answer"]!=mixed["answer"])))


def study(t,i):
    dest=Path(f"v2sourceviewr{i}")
    old=Path(f"v2sourceview{i}")
    if not lessons(t,i,dest):return
    if not (report.DATA/dest/"repeat.json").exists():return
    prior.study(t,i,"v2sourceviewr",768)
    a=report.read(dest/"repeat.json")["proof"]
    b=report.read(old/"repeat.json")["proof"]
    assert a["spec"]["prior"]==digest(old/"repeat.json")
    assert a["spec"]["generated"]==digest(dest/"collect.json")
    assert a["spec"]["checked"]==digest(dest/"verify.json")
    assert a["spec"]["errors"][2]==sum(z["failed"]for z in t["experience"]if z["seed"]==i)
    assert all(a["spec"][k]==b["spec"][k]for k in ("columns","examples","epochs","fresh","batch","rate"))
    for m,s in a["arms"].items():
        assert s["before"]==b["arms"][m]["before"]and s["params"]==b["arms"][m]["params"]
    for group in ("repeat","further"):
        if (report.DATA/dest/group/"replay.json").exists():crossed(t,i,old,dest,group)


def results():
    t=defaultdict(list)
    for i in (1,2,3):study(t,i)
    return t


def emit():
    t=results()
    for k,rows in t.items():
        for j in range(0,len(rows),1000):
            report.output(f"sourceviewr_{k}_{1+j//1000:02d}.csv",rows[j:j+1000])
    print("SOURCEVIEWR",{k:len(v)for k,v in t.items()})


if __name__=="__main__":emit()
