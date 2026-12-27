"""PINPOINT. Locate reply suppression within the original 192 short visits.

Observe the first output in its real history. The simultaneous uncoupled
top symbol here is only a diagnostic, never an independent conversation.
"""
from pathlib import Path
from collections import defaultdict
import sys,hashlib,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import rows,buckets
import blueleaf_cases as cases

SCORES=("quiet","exact","first","attempt","sent","suppressed","relay","lexical","native","denied",
        "no_start","spoken","false_stop","yes","unwanted","bad","limit","prior","fixed","broke")
STUDIES=("brocade","bobbin")


def totals(data):
    table=[]
    ref=cases.dataset()
    for (study,i,arm),group in sorted(buckets(data,"study","seed","arm").items()):
        assert len(group)==384
        grouped=buckets(group,"j")
        assert len(grouped)==192
        for (j,),batch in grouped.items():
            src=ref[j]
            assert len(batch)==len(src["turns"])
            for t,row in enumerate(batch):
                assert row["t"]==t and row["kind"]==src["kind"] and row["first"]==int(t==0)
                assert row["quiet"]==int(not src["turns"][t][1])
                assert row["denied"]==int(not row["quiet"]and not row["sent"])
                assert row["suppressed"]==int(row["native"]and not row["attempt"])
                assert row["fixed"]-row["broke"]==row["exact"]-row["prior"]
                assert row["yes"]==int(not row["quiet"]and row["exact"])
                assert row["no_start"]==int(not row["quiet"]and not t and not row["sent"])
                assert row["false_stop"]==int(not row["quiet"] and not row["attempt"])
                assert row["unwanted"]==int(row["quiet"]and row["sent"])
                assert row["spoken"]==int(not row["quiet"]and row["sent"])
                assert row["relay"]+row["lexical"]<=1
        for category,scope in (("all",group),("opening",[x for x in group if x["first"]]),
                               ("later",[x for x in group if not x["first"]])):
            for k,v in (("any",scope),("reply",[x for x in scope if not x["quiet"]]),
                        ("hold",[x for x in scope if x["quiet"]])):
                stats={key:sum(z[key]for z in v)for key in SCORES}
                assert stats["spoken"]+stats["denied"]+stats["quiet"]==len(v)
                table.append(dict(study=study,seed=i,arm=arm,scope=category,request=k,n=len(v),**stats))
    return table


def verify():
    records=list(rows("turns","pinpoint"))
    assert records and list(rows("summary","pinpoint"))==totals(records)
    for group in totals(records):
        if group["request"]=="reply"and group["scope"]!="all":
            print(*(group[k] for k in ("study","seed","arm","scope","n","denied","yes","prior","suppressed")))


def stamp(x):return hashlib.sha256(json.dumps(x,sort_keys=True,allow_nan=False).encode()).hexdigest()


def scan(home,study):
    deck=cases.dataset()
    def read(p):return json.loads(p.read_bytes())
    old={(r["seed"],r["arm"],r["j"]):r for r in rows("earlier",study)}
    for r in rows("runs",study):
        i,arm=r["seed"],r["arm"]
        p=home/("v2"+study+"27")/(arm+str(i))
        e,d=(read(p/(name+".json"))for name in ("exam","repeat"))
        assert e["proof"]==d["proof"]and stamp(e["proof"])==r["exam"]==e["stamp"]==d["stamp"]
        assert hashlib.sha256((p/"repeat.json").read_bytes()).hexdigest()==r["replay"]
        prior=read(home/("v2blueleaf"+str(i))/"parent"/"ordinary0_answers.json")
        proof=e["proof"]["legacy"]
        assert stamp(prior)==proof["history"]
        for j,case in enumerate(deck):
            b,k=str(j//12),j%12
            current=proof["book"][b]
            before,after=prior[b]["rows"][k],current["rows"][k]
            ref=old[i,arm,j]
            assert (ref["now"],ref["former"],ref["kind"])==(after["complete"],before["complete"],case["kind"])
            for t,(prev,mark,trace)in enumerate(zip(before["marks"],after["marks"],current["steps"],strict=True)):
                raw=trace["attempt"][k][0]
                used=trace["tape"]["ids"][k][0]
                gate=trace["routes"][k][0]
                native=trace["solo"][k][0]
                assert 0<=raw<4096 and 0<=native<4096 and 0<=gate<17
                sent=int(used!=3)
                assert sent==int(mark["length"]>0)
                q=mark["quiet"]
                yield dict(study=study,seed=i,arm=arm,j=j,t=t,kind=case["kind"],
                    quiet=q,exact=mark["exact"],first=int(t==0),attempt=int(raw!=3),sent=sent,
                    suppressed=int(native!=3 and raw==3),relay=int(gate==1),lexical=int(gate>=2),
                    native=int(native!=3),denied=int(not q and not sent),no_start=int(not q and not t and not sent),
                    spoken=int(not q and sent),false_stop=int(not q and raw==3),yes=int(not q and mark["exact"]),
                    unwanted=mark["unwanted"],bad=mark["blocked"],limit=mark["limit"],prior=prev["exact"],
                    fixed=int(mark["exact"]>prev["exact"]),broke=int(prev["exact"]>mark["exact"]),
                    example=stamp([j,t,mark,prev,raw,used,gate,native]))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if len(sys.argv)>1:
        import report
        records=[v for study in STUDIES for v in scan(Path(sys.argv[1]),study)]
        for key,data in (("turns",records),("summary",totals(records))):
            for j in range(0,len(data),480):
                report.output("pinpoint_"+key+"_%03d.csv"%(j//480+1),data[j:j+480])
    verify()
