"""CLEARSPAN. Exact retrospective accounting on published monitoring curves."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import grover_cases as c
from test_propername_public import table


def account(rows,marks,tag,need):
    """Floor is the minimum of the preceding 25 pre-step checks.
    Include the final post-step grade too, even for a one-interval span.
    """
    first=marks["mastery"]
    last=marks["arrival"] if marks["arrival"]>=0 else rows[-1]["step"]
    prepared=first>=0
    if not prepared:first=last
    assert 0<=first<=last and first%25==last%25==0 and need in (297,300)
    m=first//25
    end=last//25
    peak=max(row["monitor"] for row in rows[:m+1])
    prior=peak
    n=0
    spans=[]
    for j in range(m+1,end+1):
        a,b=rows[j-1:j+1]
        assert (a["step"],b["step"])==(25*j-25,25*j)
        assert 0<=b["floor"]<=300
        lowest=min(a["practice"],b["floor"],b["practice"])
        clean=int(lowest>=need)
        if not spans or clean!=spans[-1]["clean"]:
            spans.append(dict(**tag,need=need,segment=len(spans),clean=clean,
                              start=a["step"],before=a["monitor"],lowest=300,
                              repairs=0,spoils=0,new=0))
        r=spans[-1]
        r.update(end=b["step"],after=b["monitor"],lowest=min(r["lowest"],lowest))
        r["repairs"]+=(b["flags"]&~a["flags"]).bit_count()
        r["spoils"]+=(a["flags"]&~b["flags"]).bit_count()
        r["new"]+=max(0,b["monitor"]-peak)
        peak=max(peak,b["monitor"])
        n+=1
    for r in spans:
        gain=r["after"]-r["before"]
        assert gain==r["repairs"]-r["spoils"]
        duration=r["end"]-r["start"]
        major=r["clean"]and duration>=500 and gain>=58
        r.update(gain=gain,duration=duration,major=int(major),
                 transition=int(major and r["before"]<=34 and r["after"]>=104))
    rec=dict(**tag,need=need,prepared=int(prepared),first=first,last=last,
             first_score=rows[m]["monitor"],last_score=rows[end]["monitor"],
             delayed=marks["delayed"],reserved=marks["reserved"],prior=prior,peak=peak)
    for name,flag in (("clean",1),("disrupted",0)):
        part=[z for z in spans if z["clean"]==flag]
        rec[name]=len(part)
        for field in ("duration","gain","repairs","spoils","new"):
            rec[name+"_"+field]=sum(r[field] for r in part)
    assert rec["clean_new"]+rec["disrupted_new"]==peak-prior
    assert rec["clean_gain"]+rec["disrupted_gain"]==rows[end]["monitor"]-rows[m]["monitor"]
    assert rec["clean_duration"]+rec["disrupted_duration"]==last-first==25*n
    parts=[z for z in spans if z["clean"]]
    top=max(parts,key=lambda z:z["gain"],default=None)
    rec.update(longest=max((r["duration"]for r in parts),default=0),
               best=top["segment"]if top else -1,maximum=top["gain"]if top else 0,
               major=int(any(z["major"]for z in parts)),
               transition=int(any(z["transition"]for z in parts)))
    return rec,spans


def fixture():
    # A perfect trace, an invisible pre-step loss, then an apparent rise
    # that is mostly a return to a high already reached on the monitor.
    def row(j,count):return dict(step=j*25,monitor=count,practice=300,floor=300,flags=(1<<count)-1)
    rows=[row(j,10+min(100,j*5)) for j in range(21)]
    tag=dict(study="example",seed=0,arm="test")
    m=dict(mastery=0,arrival=500,delayed=0,reserved=0)
    r,s=account(rows,m,tag,300)
    assert r["clean_new"]==r["clean_gain"]==100 and r["transition"]and len(s)==1
    rows[10]["floor"]=299
    r,s=account(rows,m,tag,300)
    assert len(s)==3 and r["disrupted_gain"]==5 and not r["major"]and r["longest"]==250
    assert account(rows,m,tag,297)[0]["transition"]
    rows[10]=dict(row(10,0),floor=296)
    r,s=account(rows,m,tag,297)
    assert r["disrupted_gain"]==-55 and r["clean_gain"]==155 and r["clean_new"]==100
    assert s[2]["repairs"]==110 and s[2]["new"]==55
    rows[20]["practice"]=295
    assert account(rows,m,tag,297)[1][-1]["clean"]==0
    assert not account(rows,dict(m,mastery=-1,arrival=-1),tag,297)[1]


def collect():
    fixture()
    out=dict(spans=[],totals=[],decisions=[])
    for study in ("grover","forkline","tramline"):
        writer=study=="tramline"
        key=lambda v:(v["arm"],v["seed"])
        ready={key(q):q for q in table(study,"endpoints"if writer else "results")}
        groups=defaultdict(list)
        y=c.labels("rc")[1]
        for z in table(study,"steps"if writer else "series"):
            if key(z)not in ready:continue
            letters=z["monitor_code" if writer else "monitor_answers"].replace(".","")
            flags=sum((1<<j)for j,(token,ref) in enumerate(zip(letters,y,strict=True))
                      if token==c.SYMBOLS[ref])
            assert flags.bit_count()==z["monitor"]
            groups[key(z)].append(dict(step=z["step"],monitor=z["monitor"],
                                       practice=z["practice"],floor=z["floor"],flags=flags))
        assert groups.keys()==ready.keys()
        for (a,i),rows in sorted(groups.items()):
            assert [v["step"] for v in rows]==list(range(0,32001,25))
            tag=dict(study=study,arm=a,seed=i)
            values=ready[a,i]
            marks=c.measure(rows,values["reserved"])
            assert all(values[k]==v for k,v in marks.items())
            for threshold in (297,300):
                r,s=account(rows,marks,tag,threshold)
                out["spans"].extend(s)
                out["totals"].append(r)
    by=defaultdict(list)
    for q in out["totals"]:by[q["study"],q["arm"],q["need"]].append(q)
    for (study,a,threshold),values in sorted(by.items()):
        full={q["seed"]for q in values}=={1,2,3}
        good=sum(z["delayed"] for z in values)
        n=sum(z["major"]for z in values)
        t=sum(z["transition"]for z in values)
        out["decisions"].append(dict(study=study,arm=a,need=threshold,n=len(values),
               delayed=good,major=n,transition=t,full=int(full),substantial=int(full and good==n==3),
               uninterrupted=int(full and good==t==3)))
    return out


if __name__=="__main__":
    assert not sys.flags.optimize
    data=collect()
    assert data["totals"]
    for name,expected in data.items():assert expected==list(table("clearspan",name)),name
    print("CLEARSPAN",len(data["totals"]),len(data["spans"]))
