"""Cross-check prior signatures before exporting numbers. No private state in tables."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import crosscheck_run as study
import crosscheck_counts as public
from crosscheck_run import lab,pin,sha,cases,setup
from report import output


def reading(r):
    p=r["prob"]
    a,b,*_=sorted(range(4),key=lambda k:-p[k])
    assert a==r["order"]
    return dict(request=r["query"],reading=pin(r),bank=r["bank"],order=a,second=b,cue=r["rank"],
                site=r["site"],depth=r["depth"],logical=r["logical"],read=r["actual"],
                **dict(zip(public.NAMES,[round(v*public.UNIT)for v in p],strict=True)))


def collect(h,i):
    d=study.place(h,i)
    cfg,base=study.settings(h,i)
    check,a,b=[lab.sealed(d/(key+".json"))for key in ("check","exam","repeat")]
    assert check["proof"]["cfg"]==cfg==a["proof"]["cfg"] and a["proof"]==b["proof"]
    block=a["proof"]["items"]
    assert check["proof"]["items"]==[block[j]for j in (0,36,103)]
    records=[];tests=[]
    for n,item in enumerate(block):
        stamp,answers=study.native(h,i,base,n)
        assert (item["prior"],item["n"])==(stamp,n)
        for k,(r,orig,(role,text)) in enumerate(zip(item["history"],answers,
                                           cases.deck(i)[n]["turns"],strict=True)):
            assert all(orig[key]==v for key,v in r.items())
            records.append(dict(seed=i,n=n,k=k,prior=stamp,role=role,**reading(r)))
        if not cases.fork(i,n):
            assert item["extra"]is None
            continue
        j=n//4
        extra=item["extra"]
        for k,(test,r)in enumerate(zip(cases.branches(i,j),extra["values"],strict=True)):
            panel,family,noun,form,alt,stop,line,verb=test
            assert r["query"]==pin(line)
            tests.append(dict(seed=i,j=j,k=k,panel=panel,family=family,noun=noun,form=form,alt=alt,
                         stop=stop,verb=verb,before=extra["before"],**reading(r)))
    summary=dict(**cfg,receipt=pin(cfg),check=check["digest"],exam=a["digest"],repeat=b["digest"],
                 first=sha(d/"exam.json"),second=sha(d/"repeat.json"),
                 history=pin(records),items=pin(tests),charge=0,
                 ms=round(1000*a["seconds"]),again=round(1000*b["seconds"]))
    return dict(models=[summary],history=records,items=tests)


def report(h):
    data={k:[]for k in public.RAW}
    for i in (1,2,3):
        d=h/study.ROOT/str(i)
        assert d.resolve()==d
        if (d/"repeat.json").is_file():
            for k,v in collect(h,i).items():data[k].extend(v)
    data.update(public.summary(**data))
    for k,v in data.items():
        for j in range(0,len(v),480):
            output(f"crosscheck_{k}_{j//480+1:03d}.csv",v[j:j+480])
    public.verify()


if __name__=="__main__":
    setup()
    report(Path(sys.argv[1]))
