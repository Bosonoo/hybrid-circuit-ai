"""Private inputs optional. Structural fixtures only. Nothing here scores a learner."""
import sys,tempfile,json,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_storyport import refused
import storyport_pack as p
import storyport_read as r
import storyport_scores as score
from test_briar_public import check_fit
from collections import defaultdict


def structure():
    assert r.suite(1,"fixed")==("tinker",)
    refused(r.suite,1,"short")
    assert r.suite(2,"emphasis")==("briar","scenecheck")
    refused(r.suite,3,"parent")
    assert r.b.SIZE==4*p.COUNT
    with tempfile.TemporaryDirectory()as one:
        d=Path(one).resolve()
        f=d/"writer.f32"
        f.write_bytes(b"1234")
        view=r.b.mirror(d,f,b"abcd")
        assert (view/f.name).read_bytes()==b"abcd"and f.read_bytes()==b"1234"
        # Reject non-finite coefficients with a matching header and an
        # otherwise valid file layout. Small stand-in for 52,464,160 floats.
        from unittest.mock import patch
        with patch.object(p,"COUNT",1):
            f.write_bytes(b"\0\0\x80\x7f")
            for k in p.NAMES:
                if k!="writer.f32":(d/k).write_bytes(b"{}")
            docs={k:[(d/k).stat().st_size,p.sf.digest(d/k)]for k in p.NAMES}
            x=dict(seed=1,arm="fixed",trainer=p.sf.digest(p.HERE/"storyport_run.py"),whole=docs[f.name][1],files=docs)
            (d/"return.json").write_text(json.dumps(x))
            try:p.verify(d,1,"fixed")
            except AssertionError:pass
            else:raise AssertionError("bad floats should stop before scoring")
    print("STORYPORT local path and numeric rejection passed")


def fixture(i,a,deck):
    w="b"*64
    h="f"*64
    cfg=dict(seed=i,arm=a,scope="whole"if a in ("fixed","varied")else a,model=p.approved.MODEL,
        schedule="cosine50",count=p.COUNT,start=p.PARENTS[i-1],state=28197,faster=4524288,
        steps=1024,first=100,horizon=256 if a=="short"else 1024,action=4 if a=="emphasis"else 1,deck=deck,
        shares=[.5,.25,.25],width=1024,chunk=256,groups=4,end=p.fade(1024),rate=.0003,lower=.1,
        optimizer="Adam",clip=1,bits="bf16",programs={n[:-3]:hashlib.sha256(v).hexdigest()for n,v in p.scripts().items()})
    tape=[dict(step=j,lr=p.fade(j),lower=.1*p.fade(j),loss=1,norm=.5,source=[1,2,3,4],proof=h)
          for j in range(1,1025)]
    whole=dict(count=1,loss=1.,norm=.1,request=.01,signal=h)
    common=dict(spec=cfg,peak=123,maximum=65,changes=dict(earlier=1,plain=1),control=dict(eligible=p.COUNT,parity=1),
                earlier=dict(whole=whole,short=dict(whole,count=0),reset=dict(count=0),earlier=h),
                elapsed=100.,combined=w)
    def record(start,n):
        return dict(**common,start=start,end=n,history=tape[:n],durations=[.01]*n,restored=10 if start else 0)
    pilot=dict(record(0,200),permit=True,seconds=2.,projection=200.)
    pre=record(0,110)
    end=record(100,1024)
    snap=dict(proof=h,file=h,params=h,live=h,spec=p.stamp(cfg),at=100,history=p.stamp(tape[:100]),
              durations=p.stamp(end["durations"][:100]))
    data=dict(zip(("pilot.json","pre.json","fit.json","step100.json"),(pilot,pre,end,snap),strict=True))
    p.records(data,i,a,w)
    original=json.loads(json.dumps(data))
    original["fit.json"]["history"][102]["loss"]=3.1
    refused(p.records,original,i,a,w)
    info={"whole":w,"files":{key:[0,h]for key in data}}
    target=defaultdict(list)
    assert score.add_fit(target,i,a,end,pre,snap,info)==w
    check_fit(target)
    assert len(json.dumps(end))<2**20 and len(json.dumps(pilot))<199999


if __name__=="__main__":
    structure()
    assert len(sys.argv)in (1,4)
    for i,path in enumerate(sys.argv[1:],1):
        raw=Path(path).read_bytes()
        info=p.approved_input(raw,i)
        for a in p.ALLOW:
            fixture(i,a,info["lessons"][a if a in ("fixed","varied")else "briar"])
        print("STORYPORT fixture",i,"all five settings including corruption checks")
