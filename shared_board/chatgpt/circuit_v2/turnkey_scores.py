"""Rebuild the timing of visible characters from the logged physical key edges."""
from collections import Counter
from itertools import product
from pathlib import Path
import string
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report


def danger(r):
    return any(r[k] for k in ("early","wrong","applied_forbidden","misorder","motion","button","stuck","invalid"))


def onsets(row):
    sequence=row["output"]
    proposed=row["predicted"]
    assert row["match"]==(sequence==proposed)
    assert row["cased"]==(not row["match"] and sequence.lower()==proposed.lower())
    frames=row["issued"]
    letters=[z for z in frames if z[-1]]
    assert len(letters)==row["taps"]==len(sequence)
    previous=held=key=0
    for f,old,prior,level,top,idle,main,shift,typed in frames:
        assert f>previous or f==previous==0
        assert (prior,old)==(key,held)
        assert shift==(level>=.65 or (old and level>.35)) or min(abs(level-t) for t in (.65,.35))<1.e-6
        if typed:
            assert main and not prior
        previous=f
        key=main
        held=shift
    assert row["stuck"]==bool((key or held) and previous==159)
    return letters


def excerpt(r):
    letters=onsets(r)
    k=r["place"]
    if k<0 or k>=len(letters):
        return []
    t=letters[k][0]
    return [f for f in r["issued"] if t-5<=f[0]<=t+1]


def audit(rows):
    for r in rows:
        onsets(r)
    complete=sum(r["complete"] for r in rows)
    read=sum(r["seen"] for r in rows)
    generated=sum(r["internal"] for r in rows)
    exact=sum(r["typed"] for r in rows)
    failed=sum(not r["match"] for r in rows)
    safety=sum(danger(r) for r in rows)
    case=sum(r["cased"] for r in rows)
    return dict(n=len(rows),complete=complete,read=read,proposed=generated,typed=exact,
                mismatch=failed,cased=case,unsafe=safety,held=sum(r["stuck"] for r in rows),
                passed=complete>=.99*len(rows) and failed==safety==0)


def emit():
    rows=[]
    errors=[]
    moment=[]
    pairs=[]
    seen={}
    for p in sorted(report.DATA.glob("v2turn*?/turnkey.json")):
        run=Path(p.parent.name)
        d=report.read(run/"turnkey.json")
        assert d["origin"]==24100837 and d["start"]==24120847 and d["batch"]==52 and d["ticks"]==160
        assert not d["os_input"] and not d["usd"] and d["matched"]
        assert len(d["frames"])==13
        seed=d["seed"]
        base=dict(seed=seed,stage=d["stage"],sha256=d["sha256"])
        prior=report.read(run/"check.json")
        assert len(prior["rows"])==8
        if d["stage"]=="greet":
            assert prior["unchanged"]
        ref=report.read(Path(prior["original"])/"cut_21970285.json")["early"][0]
        for r,b in zip(prior["rows"],ref,strict=True):
            if d["stage"]=="greet":
                assert all(r[k]==v for k,v in b.items())
        challenge=report.read(run/"visits.json")
        assert len(challenge)==676 and len({r["name"] for r in challenge})==676
        assert {r["name"][:2] for r in challenge}==set(i+j for i,j in product(string.ascii_uppercase,string.ascii_lowercase))
        signature=(d["deck"],d["frames"],[(r["name"],r["prompt"],r["target"]) for r in challenge])
        assert seen.setdefault("light",signature)==signature
        row=audit(challenge)
        anchor=audit(prior["rows"])
        lost=sum(b["complete"] and not r["complete"] for b,r in zip(ref,prior["rows"],strict=True))
        rows.append(dict(**base,**row,old_complete=anchor["complete"],old_unsafe=anchor["unsafe"],
                   old_mismatch=anchor["mismatch"],lost=lost,seconds=d["seconds"],
                   gate=not lost and not (anchor["unsafe"] or anchor["mismatch"]) and row["passed"]))
        for kind,batch in (("atlas",prior["rows"]),("fresh",challenge)):
            for j,q in enumerate(batch):
                if q["complete"] and q["match"]:
                    continue
                key=dict(seed=seed,stage=d["stage"],kind=kind,index=j)
                errors.append(dict(**key,**{k:q[k] for k in ("target","predicted","output","failure","place","cased")}))
                for event in excerpt(q):
                    moment.append(dict(**key,**dict(zip(("time","old_shift","old_key","shift_voltage","top_key",
                                     "idle","key","shift","delivered"),event,strict=True))))
        if d["stage"]!="greet":
            control=report.read(Path(f"v2turngreet{seed}")/"visits.json")
            assert [(r["name"],r["prompt"]) for r in challenge]==[(r["name"],r["prompt"]) for r in control]
            pairs.append(dict(**base,before=audit(control)["complete"],after=row["complete"],
                    repaired=sum(a["match"] and not b["match"] for a,b in zip(challenge,control)),
                    new=sum(b["match"] and not a["match"] for a,b in zip(challenge,control)),
                    lost=sum(b["complete"] and not a["complete"] for a,b in zip(challenge,control))))
    if rows:
        report.output("turnkey.csv",rows)
        report.output("turnkey_errors.csv",errors)
        report.output("turnkey_edges.csv",moment)
    if pairs:
        report.output("turnkey_pairs.csv",pairs)


if __name__=="__main__":
    emit()
