"""Offline functional checks for the TOWNHALL user surface. Synthetic visits only."""
from pathlib import Path
import csv,sys,tempfile,io,hashlib,json,contextlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
import townhall_trial as t
from townhall_trial import model


def digest(pieces):
    return hashlib.sha256(json.dumps(pieces,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def rejects(f):
    try:f()
    except (ValueError,OSError):return
    raise AssertionError("invalid action accepted")


def validate(result,reference,part):
    record=reference[part]
    for k,v in (("pieces",result["tape"]["ids"]),("raw",result["attempt"]),("route",result["routes"])):
        actual=digest([x for x in v[0]if x>=0])
        assert record["cpu_"+k]==actual,(k,actual,record["cpu_"+k])


def check(h,i):
    metadata=Path(__file__).parent/"metrics"/"townhall_items_001.csv"
    with metadata.open(encoding="utf-8-sig")as f:
        ref={r["part"]:r for r in csv.DictReader(f)if r["seed"]==str(i)and r["j"]=="48"and r["panel"]=="ask"}
    assert len(ref)==2
    v=t.new(h,i)
    with tempfile.TemporaryDirectory(dir=h,prefix="townhall_test_")as tmp:
        v.d=Path(tmp)
        rejects(lambda:v.handle(":save"))
        rejects(lambda:v.handle(":load ../any.pt"))
        rejects(lambda:v.handle(":demo other"))
        for invalid in ("!"*24,"word "*53,"bad\033[30m","word "+"v"*2048):
            rejects(lambda:v.handle(invalid))
        assert not v.t.clock.ticks and v.state is None
        opening,request,post=t.example("ask")
        assert v.handle(opening)
        assert v.t.clock.ticks==41
        original=v.state
        log=io.StringIO()
        with contextlib.redirect_stdout(log):v.handle(":save")
        token=log.getvalue().split()[-1]
        assert t.STATE.fullmatch(token)
        rejects(lambda:v.handle(":demo ask"))
        rejects(lambda:v.handle(":load "+token))
        stored=tuple(v.d.glob("visits/*.pt"))
        assert len(stored)==1
        assert opening.encode()not in stored[0].read_bytes()
        validate(v.step(request),ref,"response")
        validate(v.step(post),ref,"post")
        assert v.handle(":new")and v.state is None
        rejects(lambda:v.handle(":load "+token[:-1]+("0"if token[-1]!="0"else "1")))
        assert v.state is None and v.t.clock.ticks==0
        v.handle(":load "+token)
        assert all(model.torch.equal(a,b)for a,b in zip(v.state,original,strict=True))
        validate(v.step(request),ref,"response")
        assert not v.handle(":quit")
        assert len(list(v.d.glob("visits/*")))==1
        print("TOWNHALL CLI",i,"raw, routing, delivered tape, new, restore and rejection OK")


if __name__=="__main__":
    t.setup()
    for i in sys.argv[2:]:check(Path(sys.argv[1]),int(i))
