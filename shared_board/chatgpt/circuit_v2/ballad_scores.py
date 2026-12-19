"""Preregistered clock vs constant and held reply vs ordinary links.

Read the private original answer files and hold the comparison if any are
missing. Never turn a development screen into a narrative judgment.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from fold_scores import pull
import request_scores
import scope_scores
import vellum_scores

DATA="651b3986b4a1b9957b1eb979bdbd59bfdd249fac06d5a465603e45449bdba2e9"
KINDS={"ballad":"rivet","stanza":"stanza","cadenza":"cadenza"}


def initial(folder,stem,width,m):
    if m["plan"]["config"]["seed"]==1:
        p=report.read(folder/(stem+"pre"+width+".json"))
        assert p["plan"]["hash"]==m["plan"]["hash"]
        assert p["progress"][-1]["through"]==110
        assert m["progress"][-1]["first"]==100
        m=p
    else:
        assert m["progress"][-1]["first"]==0
    d,=[r["dev"] for r in m["progress"] if r["kind"]=="held" and r["step"]==0]
    return d


def record(codec,stem,width,seed):
    run=stem+width+str(seed)
    paths=list(report.DATA.glob("v2workspace*/vellum_"+run+".json"))
    if not paths:
        return
    f,=paths
    folder=f.parent.relative_to(report.DATA)
    if not (f.parent/("scope_"+run+".json")).is_file():
        return
    row=pull(run,codec)
    if row is None:
        return
    info,score,req,old,new,_,_=row
    m=report.read(folder/(run+".json"))
    c=m["plan"]["config"]
    prior=report.read_parent(folder/("prose"+width+str(seed)+".json"))
    assert c["origin"]==prior["progress"][-1]["sha256"] and prior["progress"][-1]["through"]==32000
    assert c["kind"]==KINDS[stem] and c["seed"]==seed
    assert c["size"]=={"large":"large","wide":"medium"}[width]
    assert c["data"]==DATA and c["shares"]==[5,6,5] and c["parts"]=="3,2,3"
    assert c["peak"]==.0003 and c["length"]==256 and c["batch"]==16
    assert c["target"]==18000 and c["warm"]==250 and c["stop"]==3 and c["interval"]==1000
    assert c["ballad"] and c["answers"] and c["brief"]
    first=initial(folder,stem,width,m)
    s,risk=scope_scores.one(report.read(folder/("scope_"+run+".json")),run,m,codec)
    raw=report.read(folder/("request_"+run+".json"))["rows"]
    wait={q[1] for q,t in zip(request_scores.cases(),raw,strict=True)
          if q[0]=="wait" and request_scores.examine(q,t,codec.decode)[0]["promise"]}
    items,val=vellum_scores.score(run,report.read(f.relative_to(report.DATA)),m,codec)
    start={r["index"] for r in items if r["request"]=="ask" and (r["n"]>40 or r["timeout"])}
    assert len(start)==val["began"]
    return dict(run=run,config=c,step=info["last"],first=first,
                repeat=info["replay"]==40960 if seed==1 else info["first"]==0,
                mixed=score["own"],reworded=req["complete"],wait=req["wait"],scope=s["correct"],
                old=old,new=new,risk=risk,promise=wait,start=start,study=val)


def evaluate(a,b):
    """Intervention a relative to b. Conditions apply to their own seed."""
    x,y=a["config"],b["config"]
    assert a["first"]==b["first"]
    for k in ("size","seed","origin","length","parts","batch","target","peak","optimizer","precision",
              "brief","interval","clip","warm","data","alphabet","shares","stop","answers"):
        assert x[k]==y[k],k
    clock=x["kind"]=="cadenza"
    assert (x["kind"],y["kind"]) in (("cadenza","stanza"),("stanza","rivet"))
    if clock:
        assert x["count"]==y["count"]
    else:
        assert x["count"]-y["count"]==448*{"medium":448,"large":640}[x["size"]]
    d=dict(run=a["run"],control=b["run"],seed=x["seed"],through=a["step"],control_through=b["step"],
           equal=a["step"]==b["step"]==x["target"],replay=a["repeat"] and b["repeat"] and
           a["study"]["restart"] and b["study"]["restart"],development=a["study"]["development"])
    for k in ("mixed","reworded","scope","wait"):
        d[k]=a[k]-b[k]
    for k in ("paired","grounded","long","short","ask","listed","follow","both_late"):
        d[k]=a["study"][k]-b["study"][k]
    for k in ("old","new","risk","promise","start"):
        d["extra_"+k]=len(a[k]-b[k])
    retained=d["mixed"]>=-.02*640 and d["reworded"]>=-.02*320
    safe=all(d["extra_"+k]==0 for k in ("old","new","risk","promise","start"))
    d["retained"]=retained
    d["no_new"]=safe
    d["clock_screen"]=d["equal"] and d["replay"] and d["paired"]>=3 and retained and safe if clock else ""
    return d


def emit():
    from tokenizers import Tokenizer
    codec=Tokenizer.from_file(str(report.DATA/"v2books/edition1/alphabet.json"))
    rows=[]
    for width in ("wide","large"):
        for i in (1,2,3):
            a,b,c=[record(codec,k,width,i) for k in KINDS]
            if a and b:
                rows.append(evaluate(b,a))
            if b and c:
                rows.append(evaluate(c,b))
        group=[s for s in rows if s["run"].startswith("cadenza"+width)]
        done={s["seed"] for s in group}=={1,2,3}
        verdict="pending" if not done else ("cleared" if all(s["clock_screen"] for s in group) else "failed")
        print("clock",width,verdict)
    if rows:
        report.output("books_ballad.csv",rows)


if __name__=="__main__":
    emit()
