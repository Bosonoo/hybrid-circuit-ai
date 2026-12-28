"""BASCULE. Endpoint reachability and donor effects on the existing fixed histories."""
import sys,json
from pathlib import Path
from hashlib import sha256
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pivot_counts import PICKS,strict,exam,pin,rows,buckets,PAIRS,SHAPE
from report import output


def report(home):
    evidence=[];records=[]
    for i in (1,2,3):
        d=home/"v2bascule28"
        if not (d/f"repeat{i}.json").exists():continue
        a,b=[json.loads((d/(t+str(i)+".json")).read_bytes())for t in ("exam","repeat")]
        doc=a["proof"]
        assert doc==b["proof"]and a["stamp"]==b["stamp"]==pin(doc)
        assert i==doc["seed"]and doc["arm"]=="quick_true"
        assert all(sha256(Path(__file__).with_name(s+".py").read_bytes()).hexdigest()==v for s,v in doc["programs"].items())
        evidence.append(dict(seed=i,program=pin(doc["programs"]),run=a["stamp"],parent=doc["parent"],items=pin(doc["table"]),
               run_ms=round(a["seconds"]*1000),again_ms=round(b["seconds"]*1000)))
        records.extend(doc["table"])
    summary,limits=check(records,evidence)
    for name,table in (("runs",evidence),("items",records),("panels",summary),("groups",limits)):
        for k in range(0,len(table),516):output(f"bascule_{name}_{k//516+1:03d}.csv",table[k:k+516])


def check(records,evidence):
    grouped=buckets(records,"seed")
    witness=buckets((v for v in rows("items","bridle")if v["arm"]=="quick_true"),"seed")
    pair=buckets((v for v in rows("items","hasp")if v["arm"]=="bind_paired"),"seed")
    ref={(r["seed"],r["arm"]):r["exam"]for r in rows("runs","bridle")}
    summary=[];limits=[]
    assert len(evidence)==len(grouped)>0
    for entry in evidence:
        i=entry["seed"]
        data=grouped[i,]
        assert pin(data)==entry["items"]and ref[i,"quick_true"]==entry["parent"]
        for k,(q,t,src,old) in enumerate(zip(data,exam(),witness[i,],pair[i,],strict=True)):
            assert q["index"]==src["index"]==old["index"]==k
            assert q["case"]==src["case"]==old["case"]==pin(t[2])and q["panel"]==t[0]and q["group"]==t[1]
            assert q["normal"]==strict(src)and q["ungated"]==strict(old)
            assert q["allow"]==src["admit"]and q["desired"]==int(bool(t[3]))
            assert 0<=q["witness"]<=q["bound"]<=q["desired"]<=1
            assert q["normal"]<=q["bound"]or not q["desired"]
            partner=data[q["paired"]]
            assert partner["paired"]==k
            if q["panel"]in PICKS:assert partner["group"]==t[1]and q["paired"]!=k
            else:assert q["paired"]==k
        for (p,),sub in buckets(data,"panel").items():
            assert len(sub)==SHAPE[p][0]*SHAPE[p][1]
            tally={k:sum(x[k]for x in sub)for k in ("normal","witness","bound","axis","ungated",
                  "cut","routed","product","repeat_gate","reverse_gate","native_other","swap_other","replace_other")}
            n=len(sub)
            both=[v for v in sub if p in PICKS and v["normal"]and data[v["paired"]]["normal"]]
            solved=sum(v["desired"]and not v["normal"] and v["witness"]for v in sub)
            impossible=sum(v["desired"]and not v["bound"]for v in sub)
            assert not any(v["normal"]and v["native_other"]for v in sub)
            summary.append(dict(seed=i,panel=p,n=n,**tally,possible_errors=solved,excluded=impossible,
                  both=len(both),both_route=sum(v["swap_other"]for v in both),both_product=sum(v["replace_other"]for v in both),
                  gate_required=sum(v["normal"]and not v["ungated"]for v in sub),
                  gate_spoiled=sum(v["ungated"]and not v["normal"]for v in sub)))
        for key,parts in PAIRS.items():
            part=[v for v in data if v["panel"]in parts]
            groups=list(buckets(part,"group").values())
            assert len(groups)==48 and all(len(q)==4*len(parts)for q in groups)
            # A withheld contact can trivially be attained by discharging both reads.
            limits.append(dict(seed=i,panel=key,n=48,
              **{k:sum(all(v[k]or (k in ("witness","bound")and not v["desired"])for v in q)for q in groups)
                 for k in ("normal","witness","bound","cut","ungated")}))
    return summary,limits


def verify():
    a,b=check(list(rows("items","bascule")),list(rows("runs","bascule")))
    assert a==list(rows("panels","bascule"))and b==list(rows("groups","bascule"))
    for q in b:print(*(q[k]for k in ("seed","panel","normal","witness","bound","cut","ungated")))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if len(sys.argv)>1:report(Path(sys.argv[1]))
    verify()
