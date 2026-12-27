"""Local validation and grading. Never decode the worker output as code or state.
Set CIRCUIT_V2_HOME to the trial directory and pass the original input directory.
"""
import sys,hashlib,json
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import crosstown_read as rr
from crosstown_read import story,torch,blue,pack,Tokenizer,w
import crosstown_scores as g
from crosstown_scores import report,sha,stamp,read
from wayside_worker import SAVES

def stimulus(home):
    ids=blue.b.encoder(home)
    cards=[story.inputs(story.c.rows(j),ids)for j in (0,1)]
    assert story.c.audit()==(story.CASES,story.RANDOM)
    data=dict(cards=cards,draws=story.c.noise().tolist(),passed=stamp(cards))
    raw=json.dumps(data,sort_keys=True,separators=(",",":"),allow_nan=False).encode("ascii")
    return raw


def compare(y,loc,step):
    # Different runtimes and GPUs need not reproduce state bits or every token.
    # Compare each actual discrete trajectory and the paired outcomes.
    rows=[]
    for j in (0,1):
        a,b=y[str(j)],loc[str(j)]
        for k in ("first","story","discuss"):
            left,right=([a[k]],[b[k]])if k=="first"else (a[k],b[k])
            for t,(l,r)in enumerate(zip(left,right,strict=True)):
                assert len(l["ids"])==len(r["ids"])==12
                for s,(c,d)in enumerate(zip(l["ids"],r["ids"])):
                    picked=lambda z:[v for v in z if v!=-1]
                    rows.append(dict(step=step,swap=j,armcode=k,turn=t,case=s,
                                     same=int(picked(c)==picked(d)),a=stamp(picked(c)),b=stamp(picked(d))))
    assert len(rows)==192
    return rows


def collect(t,home,root,tok,i,a,material):
    d=root/f"v2wayside{i}"/a
    if not (d/"repeat.json").is_file():return
    source=rr.site(root,i,a)
    first=d/"exam.json"
    second=d/"repeat.json"
    result=pack.safeobj(first.read_bytes(),5*2**20)
    assert sha(first)==sha(second)
    assert result==pack.safeobj(second.read_bytes(),5*2**20)
    assert result["seed"]==i and result["arm"]==a
    assert result["code"]==sha(Path(__file__).with_name("wayside_worker.py"))
    assert result["reader"]==sha(Path(__file__).with_name("seafold_read.py"))
    assert result["source"]==material and result["course"]==sha(source/"fit.json")
    assert set(result["results"])==set(map(str,SAVES))
    doc=pack.header((source/"return.json").read_bytes(),i,a)
    parent=read(source/"fit.json")
    assert result["course"]==doc["files"]["fit.json"][1]
    mask=torch.tensor(read(home/f"v2seafoldcourse{i}"/"queries.json")["legal"],dtype=torch.bool)
    sign=dict(seed=i,arm=a)
    t["writers"].append(dict(**sign,exam=sha(first),repeat=sha(second),**{k:result[k]for k in ("course","reader","source","code")}))
    compare_paths={0:home/f"v2campfire{i}/parent0",32000:root/f"v2crosstown_eval{i}"/a}
    for step in SAVES:
        item=result["results"][str(step)]
        head=dict(**sign,step=step)
        if step:
            snap=source/f"step{step}.json"
            assert doc["files"][snap.name][1]==sha(snap)
            assert read(snap)["full"]==item["writer"]
        else:assert parent["config"]["protocol"]["initial"]==item["writer"]
        record=parent["curve"][step//25]
        assert record["step"]==step
        seen=item["answers"]
        assert set(seen)=={"0","1"} and stamp(seen)==item["signature"]
        for q in seen.values():
            assert set(q)=={"first","story","discuss"} and len(q["story"])==4 and len(q["discuss"])==3
        cells=story.grade(seen,tok,mask)
        assert len(cells)==24
        face=g.face(cells)
        assert all(story.totals(cells)[k]==v for k,v in face.items())
        t["stages"].append(dict(**head,practice=record["practice"],monitor=record["monitor"],**face,**g.grade(cells),
                               writer=item["writer"],signature=item["signature"],ticks=item["ticks"]))
        for cell in cells:t["cases"].append(dict(**head,**{k:v for k,v in cell.items()if k!="choice"}))
        if step in compare_paths and (step or a not in ("fresh","baretail")):
            comp=compare_paths[step]
            if (comp/"repeat.json").is_file():
                obj=read(comp/"exam.json")["proof"]
                assert obj==read(comp/"repeat.json")["proof"]
                other=read(comp/"voices.json")
                if not step:assert obj["writer"]==item["writer"] and obj["tickets"]==stamp(other)
                else:assert obj["ref"]["whole"]==item["writer"] and obj["fire"]["contents"]==stamp(other)
                t["agreement"].extend(dict(**sign,**r) for r in compare(seen,other,step))
    print("WAYSIDE",i,a,[(v["step"],v["monitor"],v["median_x2"]/2,v["form_cause"],v["unsolicited"])for v in t["stages"][-7:]])


def emit(home):
    work=report.DATA
    tables=defaultdict(list)
    token=Tokenizer.from_file(str(home/"v2books/edition1/alphabet.json"))
    material=hashlib.sha256(stimulus(home)).hexdigest()
    for i in (1,2,3):
        for a in pack.ALLOW:
            collect(tables,home,work,token,i,a,material)
    for name,rows in tables.items():
        for j in range(0,len(rows),500):report.output(f"wayside_{name}_{j//500+1:03d}.csv",rows[j:j+500])


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    emit(Path(sys.argv[1]))
