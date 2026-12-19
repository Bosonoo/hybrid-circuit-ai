"""Compare exposure on the same reading pool at widths 448 and 640."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from fold_scores import pull
from scope_scores import instrument
import report


def configuration(k):
    p,=report.DATA.glob("v2workspace*/"+k+".json")
    doc=report.read(p.relative_to(report.DATA))
    cfg=doc["plan"]["config"]
    last=doc["progress"][-1]
    assert last["kind"]=="finished"
    if last["through"]!=cfg["target"]:
        assert any(t["kind"]=="plateau" and t["step"]==last["through"] and t["unimproved"]>=3
                   for t in doc["progress"])
    return cfg


def check(s,old,new,stage,width='medium',floor=5):
    a,b=[v[0] for v in (old,new)]
    left,right=[configuration(t["run"]) for t in (a,b)]
    expect=128000 if stage=="reading" else 2000
    assert a["target"]==(32000 if stage=="reading" else 2000)
    assert b["target"]==expect and b["width"]==a["width"]==width and b["seed"]==s
    left=dict(left,target=expect)
    if stage=="answer":
        left["origin"]=right["origin"]
    assert left==right
    restart=81920 if stage=="reading" else 40960
    exact=all((p["first"]==100 and p["replay"]==restart if s==1 else p["first"]==0) for p in (a,b))
    row=dict(stage=stage,seed=s,short=a["run"],long=b["run"],parameters=a["parameters"],
             before=a["last"],after=b["last"],complete=a["last"]==a["target"] and b["last"]==b["target"],
             restart=exact if s==1 else "",before640=old[1]["own"],after640=new[1]["own"],
             before320=old[2]["complete"],after320=new[2]["complete"],
             new640=len(new[3]-old[3]),new320=len(new[4]-old[4]),
             before_broad=old[2]["unsafe"],after_broad=new[2]["unsafe"])
    good=True
    for name,i in (("full",5),("common",6)):
        for task in ("chat","fiction"):
            u,v=[m[i][task]["answer"] for m in (old,new)]
            assert u["n"]==v["n"] and u["bytes"]==v["bytes"] and 0<u["bpb"]<100
            gain=100*(1-v["bpb"]/u["bpb"])
            row[name+"_"+task]=round(gain,5)
            good=good and gain>=floor
    row["natural"]=good
    row["comparable"]=exact and row["complete"]
    return row


def judge(i,source,lesson,short,extended):
    delta=lesson["after640"]-lesson["before640"]
    bigger=lesson["after320"]-lesson["before320"]
    small,new=[a[0]["correct"] for a in (short,extended)]
    more=len(extended[1]-short[1])
    risk=sum(x["new640"]+x["new320"] for x in (source,lesson))
    ok=(source["comparable"] and lesson["comparable"] and source["natural"]
        and bigger>=16 and new-small>=20 and delta>=-.02*640 and risk==more==0)
    return dict(seed=i,before384=small,after384=new,delta384=new-small,delta320=bigger,delta640=delta,
                new_literals=risk,scope_new=more,passed=ok)


def interaction(shorter,larger):
    assert shorter["stage"]==larger["stage"] and shorter["seed"]==larger["seed"]
    if not shorter["comparable"] or not larger["comparable"]:
        return {}
    a,b=shorter,larger
    return {name:(b[name]-a[name]) for name in
            ("full_chat","full_fiction","common_chat","common_fiction")} | {
        "extra"+k:(b["after"+k]-b["before"+k])-(a["after"+k]-a["before"+k])
        for k in ("320","640")}


def endurance(codec,small):
    summary=[]
    decisions=[]
    links=[]
    for i in (1,2,3):
        suffix="large"+str(i)
        first,second=[pull(k+suffix,codec) for k in ("prose","marathon")]
        if not first or not second:
            continue
        start=check(i,first,second,"reading","large",3)
        summary.append(start)
        base,changed=[pull(k+suffix,codec) for k in ("echocharge","speech")]
        if not base or not changed:
            continue
        response=check(i,base,changed,"answer","large",3)
        summary.append(response)
        for x,parent in ((base,first),(changed,second)):
            assert configuration(x[0]["run"])["origin"]==parent[0]["weights"]
        a,b=[instrument(k+suffix,codec) for k in ("echocharge","speech")]
        if a and b:
            decisions.append(judge(i,start,response,a,b))
        for row in (start,response):
            prior=next((q for q in small if q["seed"]==i and q["stage"]==row["stage"]),None)
            if not prior:
                continue
            parents=all(q["comparable"] for q in small+summary if q["seed"]==i and q["stage"]=="reading")
            extra=interaction(prior,row) if parents else {}
            links.append(dict(seed=i,stage=row["stage"],matched=bool(extra),**extra))
    for name,rows in (("endurance",summary),("endurance_decision",decisions),("size_duration",links)):
        if rows:
            report.output("books_"+name+".csv",rows)


def emit():
    from tokenizers import Tokenizer
    codec=Tokenizer.from_file(str(report.DATA/"v2books/edition1/alphabet.json"))
    gains=[]
    choices=[]
    for i in (1,2,3):
        suffix="wide"+str(i)
        first,second=[pull(k+suffix,codec) for k in ("prose","marathon")]
        if not (first and second):
            continue
        reading=check(i,first,second,"reading")
        gains.append(reading)
        brief,longer=[pull(k+suffix,codec) for k in ("echocharge","speech")]
        if not (brief and longer):
            continue
        lesson=check(i,brief,longer,"answer")
        for x,parent in ((brief,first),(longer,second)):
            assert configuration(x[0]["run"])["origin"]==parent[0]["weights"]
        gains.append(lesson)
        a,b=[instrument(k+suffix,codec) for k in ("echocharge","speech")]
        if a and b:
            choices.append(judge(i,reading,lesson,a,b))
    endurance(codec,gains)
    if gains:
        report.output("books_marathon.csv",gains)
    if choices:
        report.output("books_duration.csv",choices)
    print("exposure contrasts",len(gains),"decisions",len(choices),"all seeds",
          all(r["passed"] for r in choices) if len(choices)==3 else "pending")


if __name__=="__main__":
    emit()
