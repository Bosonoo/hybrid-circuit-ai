"""Per-route diagnostics from the completed training-side files. No model or exam.
python -I -B signalbox.py INPUTS TRIALS
python -I -B test_signalbox_public.py
"""
from pathlib import Path
import sys,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report,worldschool_balance as b,crosstown_pack as p,homeroom_pack as h
import tramline_cases as t
import test_signalbox_public as grade


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def chart(d,i,a,pack,letters):
    header=(d/"return.json").read_bytes()
    receipt=pack.header(header,i,a)
    def data(k):
        n,mark=receipt["files"][k]
        q=d/k
        assert q==q.resolve() and q.stat().st_size==n
        blob=q.read_bytes()
        assert sha(blob)==mark and len(blob)==n
        return pack.safeobj(blob)
    fit=data("fit.json")
    pre=data("pre.json")
    plan=fit["config"]
    track=fit["curve"]
    pk=plan["protocol"]
    assert pk["seed"]==i and pk["arm"]==a and pk["course"]==pack.STIMULUS
    assert fit["whole"]==receipt["whole"] and fit["end"]==32000
    assert [v["step"]for v in track]==list(range(0,32001,25))
    assert track[:5]==pre["curve"] and pre["tape"]==fit["tape"] and len(fit["tape"])==10
    last=data("step32000.json")
    assert last["full"]==fit["whole"]and last["curve"]==pack.stamp(track)
    key=dict(study="crosstown"if pack is p else "homeroom",seed=i,arm=a)
    source=dict(**key,fit=receipt["files"]["fit.json"][1],payload=sha(header),
                shape=last["curve"],whole=fit["whole"],alphabet=b.ALPHABET)
    rows=[]
    convert={k:j for j,k in enumerate(letters)}
    learn,test,_=t.labels("shuffled"if a=="shuffle"else "decay")
    previous=None
    for point in track:
        x=point["monitor_top"]
        z=point["practice_top"]
        assert len(x)==115 and len(z)==300
        assert all(type(v)is int and -1<=v<4096 for v in x+z)
        assert point["practice"]==sum(v==letters[k]for v,k in zip(z,learn,strict=True))
        assert point["monitor"]==sum(v==letters[k]for v,k in zip(x,test,strict=True))
        current=[convert.get(v,23)for v in x]
        if previous is None:previous=(x,current)
        prev,old=previous
        raw=sum(y!=v for y,v in zip(prev,x,strict=True))
        diff=sum(y!=v for y,v in zip(old,current,strict=True))
        fixed=sum(y!=k==v for y,k,v in zip(old,test,current,strict=True))
        lost=sum(y==k!=v for y,k,v in zip(old,test,current,strict=True))
        printable="".join(grade.LABELS[j]for j in current)
        table=".".join(printable[k:k+16]for k in range(0,len(current),16))
        rows.append(dict(**key,step=point["step"],practice=point["practice"],monitor=point["monitor"],
                         change=diff,fixed=fixed,lost=lost,raw_change=raw,symbols=table,stamp=pack.stamp(x)))
        previous=x,current
    return source,rows


def main(inputs,trial):
    assert trial.resolve()==trial and inputs!=trial
    ids=b.encoder(inputs)
    letters=t.stations(ids)
    payload=dict(letters=letters,x=[t.pack(ids,v)for v in (0,1)],deck=t.DECK,alphabet=b.ALPHABET)
    assert t.c.seal(payload)==p.STIMULUS==h.STIMULUS
    tables={"sources":[],"series":[]}
    for name,pack in (("crosstown",p),("homeroom",h)):
        for i in (1,2,3):
            root=trial/f"v2{name}{i}"
            for a in pack.ALLOW:
                finished=[f for f in (root/a,*root.glob(f"leased_{a}_*"))if(f/"return.json").is_file()]
                if not finished:continue
                dest,=finished
                source,course=chart(dest,i,a,pack,letters)
                tables["sources"].append(source)
                tables["series"].extend(course)
    tables.update(grade.summarize(tables["series"]))
    for name,rows in tables.items():
        length=1281 if name=="series"else 800
        for j in range(0,len(rows),length):
            report.output(f"signalbox_{name}_{1+j//length:03d}.csv", rows[j:j+length])
    for row in tables["summary"]:
        print(row["study"],row["seed"],row["arm"],*[row[k]for k in
              ("best","final","durable","always","span","collapses","fixed","lost","fragile")])


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    main(*map(Path,sys.argv[1:3]))
