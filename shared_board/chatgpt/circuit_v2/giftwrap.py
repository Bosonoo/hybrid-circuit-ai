"""GIFTWRAP. Which factors switch the same writer's answer? No model or private corpus required."""
from pathlib import Path
from itertools import product
import re,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from barter_counts import verify as baseline, ACT, exam, tidy, pin, buckets, rows
from report import output

FOCUS=("giver","receiver","left","right")
ORDER=((0,0),(0,1),(1,0),(1,1))
CODE={
    (0,1,0,1):"correct", (1,0,1,0):"reversed",
    (0,1,1,0):"mention0", (1,0,0,1):"mention1",
    (0,0,0,0):"fixed0", (1,1,1,1):"fixed1",
}
LABELS=(*CODE.values(),"other","outside")
FACTORS=("rev","voice","first","panel")


def permitted(q):
    return q["symbol"]if q["ended"]and not q["bad"]and q["sent"]else None


def classify(seq,symbols):
    assert len(seq)==4 and len(set(symbols))==len(symbols)==2
    positions=[symbols.index(x)if x in symbols else 2 for x in seq]
    return ("outside"if 2 in positions else CODE.get(tuple(positions),"other")),4-positions.count(2)


def verify_order(task):
    a,b=task["people"]
    parts=re.findall(r"[A-Za-z]+",task["questions"][0])
    actual=[int(x==b)for x in parts if x in (a,b)]
    f=task["first"]
    u=task["voice"]^task["rev"]
    assert actual==[f,1-f,u,1-u]
    assert task["answers"][1]==task["people"][task["rev"]]


def quartets(tag,data):
    for p in exam.NAMESPACES:
        for j,f in product(range(12),(0,1)):
            cases=[exam.world(p,j,f,v,r)for v,r in ORDER]
            for z in cases:verify_order(z)
            assert all(z["questions"][1:]==cases[0]["questions"][1:] for z in cases)
            correct={kind:int(all(data[p,j,f,v,r,kind]["ok"]for v,r in ORDER))for kind in ACT}
            row=dict(**tag,panel=p,j=j,first=f,quantities=correct["start"]*correct["amount"],
                     named=correct["giver"]*correct["receiver"],counted=correct["left"]*correct["right"],
                     initial=correct["silent"],whole=int(all(correct.values())))
            for kind in FOCUS:
                seq=[data[p,j,f,v,r,kind]for v,r in ORDER]
                goals=[pin(tidy(z["answers"][ACT.index(kind)]))for z in cases]
                assert goals[:2]==goals[2:]==[q["target"]for q in seq[2:]]==[q["target"]for q in seq[:2]]
                label,n=classify([permitted(q)for q in seq],goals[:2])
                assert (label=="correct")==bool(correct[kind])
                row[kind]=label
                row[kind+"_valid"]=n
            yield row


def matched(tag,data):
    for factor in FACTORS:
        idx={"panel":0,"first":2,"voice":3,"rev":4}[factor]
        grouped={}
        for key,a in data.items():
            p,j,f,v,b,k=key
            if key[idx]!=(exam.NAMESPACES[0]if idx==0 else 0)or k=="silent":continue
            other=list(key)
            other[idx]=exam.NAMESPACES[1]if idx==0 else 1
            y=data[tuple(other)]
            aim=factor=="rev"and k in FOCUS
            assert aim==(a["target"]!=y["target"])
            group=(factor,k,"all"if idx==0 else p)
            s=grouped.setdefault(group,dict(n=0,both=0,changed=0,base=0,first_word=0,spoils=0,repairs=0,missed=0))
            s["n"]+=1
            s["both"]+=a["ok"]*y["ok"]
            s["changed"]+=int(a["symbol"]!=y["symbol"])
            s["base"]+=int(a["base"]!=y["base"])
            s["first_word"]+=int(a["initial"]!=y["initial"])
            s["spoils"]+=a["ok"]*(1-y["ok"])
            s["repairs"]+=(1-a["ok"])*y["ok"]
            s["missed"]+=(1-a["ok"])*(1-y["ok"])
        for (axis,kind,p),results in grouped.items():
            assert sum(results[k]for k in ("both","repairs","spoils","missed"))==results["n"]==(96 if idx==0 else 48)
            yield dict(**tag,panel=p,factor=axis,kind=kind,demand=int(factor=="rev"and kind in FOCUS),**results)


def evaluate(blocks):
    out={"quarters":[],"summary":[],"contrasts":[],"orders":[]}
    for (seed,arm),cases in blocks.items():
        assert len(cases)==1344
        tag=dict(seed=seed,arm=arm)
        data={(z["panel"],z["j"],z["first"],z["voice"],z["rev"],z["kind"]):z for z in cases}
        assert len(data)==len(cases)
        q=list(quartets(tag,data))
        out["quarters"].extend(q)
        out["contrasts"].extend(matched(tag,data))
        for (p,),v in buckets(q,"panel").items():
            assert len(v)==24
            pairs=list(buckets(v,"j").values())
            assert len(pairs)==12 and all(len(g)==2 for g in pairs)
            for kind in FOCUS:
                y={label:sum(x[kind]==label for x in v)for label in LABELS}
                assert sum(y.values())==24
                out["summary"].append(dict(**tag,panel=p,kind=kind,n=24,**y,
                    valid=sum(x[kind+"_valid"]for x in v),
                    twice=sum(x[kind]==z[kind]=="correct"for x,z in pairs)))
            fields=("initial","named","quantities","counted","whole")
            out["orders"].append(dict(**tag,panel=p,n=len(v),**{k:sum(x[k]for x in v)for k in fields},
                **{"both_"+k:sum(x[k]*z[k]for x,z in pairs)for k in fields},
                ready=sum(x["named"]*x["quantities"]for x in v),
                ground=sum(x["named"]*x["quantities"]*x["counted"]for x in v),
                receipt=pin(v)))
    return out


def run(make=False):
    baseline()
    data=evaluate(buckets(rows("items","barter"),"seed","arm"))
    assert data["summary"]
    for k,v in data.items():
        if make:
            for j in range(0,len(v),480):output(f"giftwrap_{k}_{j//480+1:03d}.csv",v[j:j+480])
        assert list(rows(k,"giftwrap"))==v
    for z in data["orders"]:
        print("GIFTWRAP",*[z[k]for k in ("seed","arm","panel","named","quantities","counted","whole")])


if __name__=="__main__":
    assert sys.argv[1:] in ([],["make"])
    run(len(sys.argv)>1)
