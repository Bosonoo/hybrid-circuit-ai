"""Reproduce original SIDELIGHT readings. Change only the identity of the predicted currents."""
from pathlib import Path
import argparse
import sys
from hashlib import sha256
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import sidelight_fit as base
from sidelight_fit import read,digest,store,signature,PARENTS
import sidelightr_cell as cell
from sidelightr_cell import task,old,ARMS,SPLITS

FILES=("sidelightr_fit","sidelightr_cell","lampmark_rank","sidelight_fit",
       "sidelight_cell","sidelight_lessons","midstream_run")


def folder(h,a,i):
    return h/("v2sidelightr"+a+str(i))


def previous(h,a,i,take=read):
    p=base.folder(h,a,i)
    c=take(p/"settings.json")
    assert c==base.settings(h,a,i)
    fit=base.inspect(p,take)
    rec=base.evidence(p,take)
    assert take(p/"check.json")==base.report(fit,rec)
    return c,fit,rec


def settings(h,a,i,take=read):
    c,_,_=previous(h,a,i,take)
    p=base.folder(h,a,i)
    return dict(actor=a,seed=i,body=c["weights"],settings=digest(p/"settings.json"),
        prior=digest(p/"fit.json"),exam=digest(p/"blind.json"),verified=digest(p/"check.json"),
        version=str(torch.__version__),course=signature(cell.decks()),first=c["course"],
        salt=cell.SALT,points=cell.COUNT,fee=task.COST,ridge=old.RIDGE,
        code={s:digest(Path(__file__).with_name(s+".py")) for s in FILES})


def load(p,take=read):
    box=take(p/"trained.json")
    assert box["settings"]==digest(p/"settings.json")
    for a,v in box["fits"].items():
        assert v["arm"]==a and v["threshold"] in task.CANDIDATES
        assert len(v["w"])==len(old.FEATURES)+1+(a!="original")*cell.COUNT
        assert signature([v["w"],v["threshold"]])==v["proof"]
    assert set(box["fits"])==set(ARMS)
    return box


def grade(p,take=read):
    trial=take(p/"results.json")
    assert trial["fit"]==digest(p/"trained.json")
    assert trial["verdict"]==cell.headway(trial["course"])
    assert trial["items"]==digest(p/"sites.private")
    items=read(p/"sites.private")
    for a in ARMS:
        for s in SPLITS:
            cases=items[a][s]
            r=trial["course"][a][s]
            assert len(cases)==len(cell.decks()[s])==r["passages"]
            for field in ("hit","beats","wrong"):
                k={"beats":"reachable","wrong":"false"}.get(field,field)
                assert sum(x[field] for x in cases)==r[k]
    return trial,items


def receipt(p):
    return dict(settings=digest(p/"settings.json"),fit=digest(p/"trained.json"),
       results=digest(p/"results.json"),sites=digest(p/"sites.private"))


@torch.inference_mode()
def run(h,a,i,restart=False):
    p=folder(h,a,i)
    p.mkdir(exist_ok=True)
    c,orig,held=previous(h,a,i)
    cfg=settings(h,a,i)
    def verify(file,x):
        path=p/file
        if not path.exists():
            assert not restart
            store(path,x)
        assert read(path)==x
    verify("settings.json",cfg)
    r,mask,_=base.base.restore(h,a,i)
    pins=cell.pins(r,mask)
    hashes=[sha256(x.numpy().tobytes()).hexdigest() for x in pins]
    assert hashes[0]==orig["pins"]
    decks=cell.decks()
    def one(k):
        return cell.readings(r,mask,pins,decks[k])
    # At restart re-run the guided test from saved coefficients in a new process.
    if not restart:
        course={k:one(k) for k in SPLITS[:2]}
        fits={}
        for arm in ARMS:
            data=course["lesson"][arm]
            tune=course["tune"][arm]
            w=old.fit(data)
            cut=old.tune(old.schedule(tune,w))
            fits[arm]=dict(arm=arm,w=w,threshold=cut,proof=signature([w,cut]),
                signals=base.seal(data),validation=base.seal(tune))
            if arm=="original":
                assert all(fits[arm][k]==orig[k] for k in ("w","threshold","signals","validation"))
        verify("trained.json",dict(settings=digest(p/"settings.json"),fits=fits,pins=hashes))
    else:
        course={}
    fit=load(p)
    assert fit["pins"]==hashes
    metrics={a:{} for a in ARMS}
    sites={a:{} for a in ARMS}
    seals={a:{} for a in ARMS}
    for k in SPLITS:
        records=course[k] if k in course else one(k)
        for arm in ARMS:
            m=fit["fits"][arm]
            seals[arm][k]=base.seal(records[arm])
            if k in SPLITS[:2]:
                assert seals[arm][k]==m["signals" if k=="lesson" else "validation"]
            s,rows=cell.stats(records[arm],m["w"],m["threshold"])
            if arm=="original" and k!="alternate":
                expected=orig[k] if k!="blind" else held["result"]
                assert all(s[z]==v for z,v in expected.items())
                if k=="blind":
                    assert seals[arm][k]==held["record"]
            metrics[arm][k]=s
            sites[arm][k]=rows
    verify("sites.private",sites)
    verify("results.json",dict(fit=digest(p/"trained.json"),items=digest(p/"sites.private"),
        course=metrics,signals=seals,verdict=cell.headway(metrics)))
    result,_=grade(p)
    if restart:
        check=p/"check.json"
        if not check.exists():
            store(check,receipt(p))
        assert read(check)==receipt(p)
    for arm in ARMS:
        print(a,i,restart,arm,fit["fits"][arm]["threshold"],
            [[v["hit"],v["false"],v["reachable"],round(v["ap"],4)] for v in metrics[arm].values()],
            result["verdict"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("h",type=Path)
    cli.add_argument("a",choices=PARENTS)
    cli.add_argument("i",type=int,choices=(1,2,3))
    cli.add_argument("--restart",action="store_true")
    run(**vars(cli.parse_args()))
