"""STORYPORT. Apply the unmodified local BRIAR and TINKER exams and reverse replay.

python -I -B storyport_read.py INPUTS TRIALS 2/whole 2/short 2/emphasis 2/fixed 2/varied

Weights and teaching receipts stay under v2storyport{seed}/arm. Reserve the
original study's *unused* examination slots so the existing question, reversal,
retention, and downstream diagnostics run unchanged. Fail on a competing fit.
Every evaluation starts its own process and state. No remote execution here.
"""
from pathlib import Path
import sys,subprocess,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import storyport_pack as p
import study_buffer as b
from study_volumes import split


def suite(i,a):
    assert i in (1,2,3)and a in p.ALLOW
    if a in ("varied","fixed"):return ("tinker",)
    assert i!=1
    return ("briar","scenecheck")


def placement(out,i,a):
    name=suite(i,a)[0]
    competing=out/f"v2{name}{i}"/a
    assert not competing.exists(), "original training slot exists"
    f,h=b.pin(out,"storyport",i,a)
    assert f==out/f"v2storyport{i}"/a/"writer.f32"
    doc=p.header((f.parent/"return.json").read_bytes(),i,a)
    assert doc["whole"]==h
    return f,doc


def source(home,i,a):
    import briar_read as r
    f,doc=placement(home,i,a)
    assert doc==p.verify(f.parent,i,a)
    ref=dict(seed=i,split=a,begin=p.PARENTS[i-1],n=1024,whole=doc["whole"],
             file=doc["files"]["fit.json"][1],transport=p.stamp(doc),lessons=p.approved.LESSONS[i-1])
    net=r.prev.model.create(home/f"v2seafoldcourse{i}",i,"open")
    r.w.load_flat(f,net,p.COUNT,ref["whole"])
    assert r.w.flat(net)==ref["whole"]
    net.requires_grad_(False).eval()
    r.blue.fast.enable(False)
    return net,ref


def consumer(origin,out,i,a,test,phase):
    assert test in suite(i,a)and phase in ("exam","repeat")
    f,doc=placement(out,i,a)
    data=sys.stdin.buffer.read(b.SIZE+1)
    b.verify(data,doc["whole"])
    trial=b.mirror(out,f,data)
    home=split(origin,trial)
    if test=="tinker":
        import tinker_read as r
    else:
        import briar_read as r
    b.local_wire(r.w,f,data)
    r.source=source
    if test=="scenecheck":
        import scenecheck_read as examiner
        assert examiner.r is r
        examiner.run(home,i,a,phase)
    else:
        r.run(home,i,a,phase)
    saved=out/f"v2{suite(i,a)[0]}_eval{i}"/a/((phase if test!="scenecheck"else "repeat")+".json")
    ref=r.w.read(saved)["proof"]["ref"]
    assert ref["transport"]==p.stamp(doc)and ref["whole"]==doc["whole"]
    assert placement(out,i,a)==(f,doc)
    b.verify(data,doc["whole"])


def run(origin,out,job):
    n,a=job.split("/")
    i=int(n)
    f,doc=placement(out,i,a)
    start=time.monotonic()
    from study_yielding import Cooperative
    with Cooperative(f) as reader:
        data=reader.read()
    b.verify(data,doc["whole"])
    print("STORYPORT",i,a,"loaded",round(time.monotonic()-start,1),doc["whole"],flush=True)
    for test in suite(i,a):
        for phase in ("exam","repeat"):
            cmd=[sys.executable,"-I","-B",str(Path(__file__).resolve()),str(origin),str(out),
                 "receive",n,a,test,phase]
            subprocess.run(cmd,input=data,check=True)
    assert placement(out,i,a)==(f,doc)
    print("STORYPORT",job,"validated seconds",round(time.monotonic()-start,1),flush=True)


# Reuse the original file-discovery checks, but keep its task table unchanged on disk.
b.JOBS["storyport"]=()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize and len(sys.argv)>3
    origin,out=map(Path,sys.argv[1:3])
    assert origin==origin.resolve()and out==out.resolve()and origin!=out
    split(origin,out)
    if sys.argv[3]=="receive":
        assert len(sys.argv)==8
        consumer(origin,out,int(sys.argv[4]),*sys.argv[5:])
    else:
        for job in sys.argv[3:]:run(origin,out,job)
