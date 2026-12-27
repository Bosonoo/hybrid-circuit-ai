"""Verify each immutable writer once from slow storage and replay each requested
exam in independent processes, including its original per-process hash checks.

python -I -B witness_read.py INPUTS TRIALS words 1/combined
python -I -B witness_read.py INPUTS TRIALS detail 2/whole
python -I -B witness_read.py INPUTS TRIALS all 2/whole
The 'detail' group requires the earlier STORYPORT base exams.
"""
from pathlib import Path
import sys,time,subprocess
sys.path.insert(0,str(Path(__file__).resolve().parent))
import study_buffer as b
from study_yielding import Cooperative
from study_volumes import split


def spot(out,study,i,a):
    if study=="words":
        b.JOBS["wayfarer"]=()
        import wayfarer_pack as p
        assert a in p.ALLOW
        f,mark=b.pin(out,"wayfarer",i,a)
        assert p.header((f.parent/"return.json").read_bytes(),i,a)["whole"]==mark
    else:
        import storyport_read as s
        assert study in ("detail","all")and i in (2,3)and a=="whole"
        f,doc=s.placement(out,i,a)
        mark=doc["whole"]
    assert f.is_relative_to(out)and f.resolve()==f and f.stat().st_size==b.SIZE
    return f,mark


def command_list(study,i,a):
    if study=="words":
        yield None,["child"]
    else:
        if study=="all":
            for name in ("briar","scenecheck"):
                yield "storyport_read",["receive",str(i),a,name]
        for name in ("pilotlight_read","understory","fieldkit_read","ordernote_read"):
            yield name,[str(i),"port"]


def run(src,out,study,job):
    at=time.monotonic()
    j,a=job.split("/")
    i=int(j)
    f,mark=spot(out,study,i,a)
    with Cooperative(f)as reader:raw=reader.read()
    b.verify(raw,mark)
    for name,cmd in command_list(study,i,a):
        for phase in ("exam","repeat"):
            code=Path(__file__).resolve()
            args=[*cmd,phase]
            if name is not None:code=code.with_name(name+".py")
            else:args.extend([j,a])
            subprocess.run([sys.executable,"-I","-B",str(code),str(src),str(out),*args],
                           input=raw,check=True,timeout=7200)
            b.verify(raw,mark)
            assert (f,mark)==spot(out,study,i,a)
            print("Verified",i,a,name,phase,round(time.monotonic()-at,1),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    src,out=map(Path,sys.argv[1:3])
    assert src.resolve()==src and out.resolve()==out and src!=out
    split(src,out)
    if sys.argv[3]=="child":
        assert len(sys.argv)==7
        phase,n,a=sys.argv[4:]
        i=int(n)
        f,mark=spot(out,"words",i,a)
        raw=sys.stdin.buffer.read(b.SIZE+1)
        b.verify(raw,mark)
        trial=b.mirror(out,f,raw)
        from wayfarer_read import read
        read(split(src,trial),trial,i,a,phase)
        b.verify(raw,mark)
    else:
        assert len(sys.argv)>4
        for job in sys.argv[4:]:run(src,out,sys.argv[3],job)
