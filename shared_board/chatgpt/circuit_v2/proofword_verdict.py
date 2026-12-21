"""PROOFWORD verified grading. Keep the first settings and learned vectors unchanged."""
from pathlib import Path
import argparse
import sys
from hashlib import sha256
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from proofword_fit import (base,read,digest,store,signature,PARENTS,cell,task,old,ARMS,SPLITS,
                            folder,previous,settings,load,receipt)


def headway(summary):
    assert set(summary)==set(ARMS) and ARMS==("expected","shuffled","attempt")
    assert cell.earlier.ARMS==("original","scramble","lexical")
    return cell.earlier.headway(dict(zip(cell.earlier.ARMS,(summary[x] for x in ARMS),strict=True)))


def grade(p,take=read):
    trial=take(p/"results.json")
    assert trial["review"]==digest(Path(__file__))
    assert trial["fit"]==digest(p/"trained.json")
    assert trial["verdict"]==headway(trial["course"])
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
        return cell.readings(r,mask,pins,decks[k],k)
    # At restart re-run the guided test from saved coefficients in a new process.
    if not restart:
        course={k:one(k) for k in SPLITS[:2]}
        fits={}
        for arm in ARMS:
            data=course["lesson"][0][arm]
            tune=course["tune"][0][arm]
            w=old.fit(data)
            cut=old.tune(old.schedule(tune,w))
            fits[arm]=dict(arm=arm,w=w,threshold=cut,proof=signature([w,cut]),
                signals=base.seal(data),validation=base.seal(tune))
        verify("trained.json",dict(settings=digest(p/"settings.json"),fits=fits,pins=hashes,basis={a:signature([*hashes[:3],hashes[4 if a=="shuffled" else 3],a]) for a in ARMS}))
    else:
        course={}
    fit=load(p)
    assert fit["pins"]==hashes
    metrics={a:{} for a in ARMS}
    sites={a:{} for a in ARMS}
    seals={a:{} for a in ARMS}
    for k in SPLITS:
        records,positions=course[k] if k in course else one(k)
        for arm in ARMS:
            m=fit["fits"][arm]
            seals[arm][k]=base.seal(records[arm])
            if k in SPLITS[:2]:
                assert seals[arm][k]==m["signals" if k=="lesson" else "validation"]
            s,rows=cell.stats(records[arm],m["w"],m["threshold"],positions)
            metrics[arm][k]=s
            sites[arm][k]=rows
    verify("sites.private",sites)
    verify("results.json",dict(fit=digest(p/"trained.json"),items=digest(p/"sites.private"),
        course=metrics,signals=seals,review=digest(Path(__file__)),verdict=headway(metrics)))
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
