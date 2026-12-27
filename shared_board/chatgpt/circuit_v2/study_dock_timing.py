"""Run the existing scratch-and-archive routine when timing.json is already present.

Applies to the two seed 1 TEMPER runs only. Leave the original receipt unchanged.
Uses the same worker programs, fresh scratch directory, local accounting and
full-copy checks. Refuse any other files before beginning.
"""
import os,shutil,sys,time,subprocess,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import study_crossdock as dock
from study_crossdock import (GIB,NUMERIC,SMALL,protected,stamp,digest,read,ThreadPoolExecutor,
                            numeric,split)


def receipt(folder,first):
    assert protected(folder).is_dir()
    found={p.name for p in folder.iterdir()}
    assert "timing.json"in found
    extras=found-{"timing.json"}
    if first:assert not extras
    else:assert extras<=set(SMALL+NUMERIC)
    f=folder/"timing.json"
    mark=stamp(f)
    return mark,digest(f)


def copy_small(src,dst,checks,prior):
    assert receipt(dst,False)==prior
    assert {p.name for p in src.iterdir()}==set(NUMERIC+SMALL)
    assert {p.name for p in dst.iterdir()}==set(NUMERIC+("timing.json",))
    pre,fit = (read(src/n) for n in ("pre.json","fit.json"))
    assert pre["history"]==fit["history"][:110] and fit["end"]==512 and fit["restored"]==10
    assert fit["spec"]==pre["spec"] and fit["spec"]["arm"]==dst.name==src.name
    assert read(src/"exam.json")["proof"]==read(src/"repeat.json")["proof"]
    for name in NUMERIC:
        assert checks[name]==(stamp(src/name),stamp(dst/name))
    for name in SMALL:
        f,a = src/name,dst/name
        assert 0<stamp(f)[2]<16*2**20
        data = f.read_bytes()
        if not a.exists():
            part = dst/(name+".copying")
            with part.open("xb") as fp:
                assert fp.write(data)==len(data)
                fp.flush()
                os.fsync(fp.fileno())
            assert part.read_bytes()==data and not a.exists()
            part.rename(a)
        assert stamp(f)[2]==stamp(a)[2] and a.read_bytes()==data
        checks[name] = stamp(f),stamp(a)
    assert receipt(dst,False)==prior
    assert {p.name for p in dst.iterdir()}==set(NUMERIC+SMALL+("timing.json",))
    return fit["combined"]


def run(src,out,arm):
    assert os.name=="nt"and src.drive!=out.drive and arm in dock.ALLOWED["temper"]
    assert shutil.disk_usage(src).free>=21.5*GIB and shutil.disk_usage(out).free>=18*GIB
    dst=protected(out/"v2temper1"/arm)
    prior=receipt(dst,True)
    data=read(dst/"timing.json")
    assert data["steps"]==200 and data["spec"]["rule"]==arm
    assert data["total"]<600 and data["maximum"]<86 and data["peak"]<=13*2**29
    root=protected(src/"v2trialbuffer")
    root.mkdir(exist_ok=True)
    bucket=protected(Path(tempfile.mkdtemp(prefix=f"temper1_{arm}_",dir=root)))
    local=bucket/dst.parent.name/arm
    tasks={}
    start=time.monotonic()
    with ThreadPoolExecutor(max_workers=1)as worker:
        for phase in ("pre","fit","exam","repeat"):
            args=[sys.executable,"-I","-B",str(dock.HERE),str(src),str(out),"temper","1",arm,str(bucket),phase]
            subprocess.run(args,check=True,timeout=28800)
            print("temper",1,arm,phase,round(time.monotonic()-start,1),flush=True)
            if phase in ("pre","fit"):
                name=NUMERIC[int(phase=="fit")]
                tasks[name]=worker.submit(numeric,local,dst,name)
        checks={k:v.result()for k,v in tasks.items()}
    identity=copy_small(local,dst,checks,prior)
    assert local.resolve()==local and local.parent.parent==bucket and bucket.parent==root
    # Delete only these newly created, identical, disposable scratch duplicates.
    for name in (*SMALL,*NUMERIC):
        f=local/name
        assert f.parent==local and checks[name]==(stamp(f),stamp(dst/name))
        f.unlink()
    local.rmdir()
    local.parent.rmdir()
    bucket.rmdir()
    print("archived",arm,identity,round(time.monotonic()-start,1),flush=True)


def test():
    import json,hashlib
    with tempfile.TemporaryDirectory()as d:
        x,y=(Path(d).resolve()/k/"corrected"for k in ("source","archive"))
        x.mkdir(parents=True)
        y.mkdir(parents=True)
        f=y/"timing.json"
        f.write_bytes(b"first")
        prior=receipt(y,True)
        for name in SMALL:(x/name).write_text("{}")
        common=dict(spec=dict(arm="corrected"),history=list(range(110)),end=512,restored=10)
        checks={}
        for j,name in enumerate(NUMERIC):
            raw=name.encode()*200
            key="file"if not j else"combined"
            target="step100.json"if not j else"fit.json"
            (x/name).write_bytes(raw)
            (x/target).write_text(json.dumps(dict(common,**{key:hashlib.sha256(raw).hexdigest()})))
            checks[name]=numeric(x,y,name)
        (x/"pre.json").write_text(json.dumps(common))
        for k in ("exam","repeat"):(x/(k+".json")).write_text(json.dumps(dict(proof="ok")))
        def reject(fn):
            try:fn()
            except AssertionError:return
            raise RuntimeError("accepted malformed fixture")
        reject(lambda:receipt(y,True))
        f.write_bytes(b"second")
        reject(lambda:copy_small(x,y,checks,prior))
        prior=receipt(y,False)
        (y/"unwanted").touch()
        reject(lambda:copy_small(x,y,checks,prior))
        (y/"unwanted").unlink()
        copy_small(x,y,checks,prior)
        assert f.read_bytes()==b"second"and all((y/n).read_bytes()==(x/n).read_bytes()for n in SMALL+NUMERIC)
        print("Timing retention, refusal and promotion verified")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if sys.argv[1:]==["test"]:test()
    else:
        assert len(sys.argv)==4
        src,out=map(Path,sys.argv[1:3])
        assert protected(out)==Path(os.environ["CIRCUIT_V2_HOME"]) and protected(src).is_dir()
        split(src,out)
        run(src,out,sys.argv[3])
