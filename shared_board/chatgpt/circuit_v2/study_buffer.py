"""Load one verified local writer once for independent, fresh-process exams.

A parent keeps read-only float32 data in RAM and sends a copy through an
anonymous pipe to each child. This is a local I/O optimization only. Each
reader still runs with fresh parameters, state, dialogue and output files.
Neither Python objects nor live states are sent. Run from the study directory.
For example
    python -I -B study_buffer.py INPUTS TRIALS crosstown 2/matrix
    python -I -B study_buffer.py INPUTS TRIALS briar 1/short
    python -I -B study_buffer.py INPUTS TRIALS scenecheck 1/whole
    python -I -B study_buffer.py INPUTS TRIALS extended 2/whole
    python -I -B study_buffer.py INPUTS TRIALS remnantr 1/whole
    python -I -B study_buffer.py INPUTS TRIALS arrivals 1/together
    python -I -B study_buffer.py INPUTS TRIALS journey 1/open
Arrivals runs HOMEROOM then ROUTEBOOK. Journey runs ROUTEBOOK on a previous
CROSSTOWN Open/Fresh return. Stations applies only ROUTEBOOK on HOMEROOM.
Pass several visits to run them one at a time. Use the ordinary commands
for parents, missing receipts or if RAM is constrained.
"""
from pathlib import Path
import re, sys, hashlib, subprocess, json, io, time
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from study_volumes import split

SIZE=52464160*4
JOBS={
    "crosstown":("crosstown","railword"),
    "crosstownr":("crosstownr",),
    "homeroom":("homeroom",),
    "breakwater":("breakwater",),
    "arrivals":("homeroom","routebook"),
    "journey":("routebook",),
    "stations":("routebook",),
    "briar":("briar","scenecheck"),
    "tinker":("tinker",),
    "extended":("briar","scenecheck","remnantr"),
    "remnantr":("remnantr",),
    "scenecheck":("scenecheck",),
    "calicor":("calicor",),
}


def sha(x):
    return hashlib.sha256(x).hexdigest()


def pin(out,group,i,arm):
    assert group in JOBS and i in (1,2,3) and re.fullmatch("[a-z]+",arm)
    stem={"scenecheck":"briar","remnantr":"briar","extended":"briar",
          "arrivals":"homeroom","journey":"crosstown",
          "stations":"homeroom"}.get(group,group)
    root=out/f"v2{stem}{i}"
    file="return.json"
    field="whole"
    if stem=="crosstownr":file="ending.json"
    if stem in ("briar","calicor","tinker"):file,field="fit.json","combined"
    folders=[root/arm,*root.glob(f"leased_{arm}_*")]
    (d,)=[v for v in folders if(v/file).is_file()]
    assert d.resolve()==d and d.is_relative_to(out)
    header=d/file
    assert header.stat().st_size<=64*2**20 and header.resolve()==header
    record=json.loads(header.read_bytes())
    mark=record[field]
    assert re.fullmatch("[0-9a-f]{64}",mark)
    f=d/"writer.f32"
    assert f.resolve()==f and f.stat().st_size==SIZE and f.is_file()
    return f,mark


def verify(raw,h,n=SIZE):
    if not isinstance(raw,bytes)or len(raw)!=n or sha(raw)!=h:
        raise ValueError("invalid float payload")


def mirror(out,f,raw):
    assert f.is_relative_to(out) and f.resolve()==f
    class Volume(type(Path())):
        def open(self,*args,**kw):
            if self==f:
                assert (args==("rb",)and not kw) or (not args and kw==dict(mode="rb"))
                return io.BytesIO(raw)
            return super().open(*args,**kw)
    return Volume(out)


def local_wire(w,f,raw):
    """Read the pinned bytes instead of mapping a file twice. Same order and finite checks."""
    import numpy as np
    import torch
    original=w.load_flat
    def read(path,net,n,check):
        if path!=f:return original(path,net,n,check)
        assert n*4==path.stat().st_size==len(raw)
        verify(raw,check,n*4)
        view=np.frombuffer(raw,dtype="<f4")
        j=0
        with torch.no_grad():
            for q in net.parameters():
                nxt=j+q.numel()
                p=view[j:nxt]
                assert len(p)==q.numel() and np.isfinite(p).all()
                q.copy_(torch.from_numpy(p.copy()).view(q.shape))
                j=nxt
        assert j==n and w.flat(net)==check
    w.load_flat=read


def consumer(h,out,group,i,arm,test,phase):
    assert group in JOBS and test in JOBS[group] and phase in ("exam","repeat")
    f,mark=pin(out,group,i,arm)
    data=sys.stdin.buffer.read(SIZE+1)
    verify(data,mark)
    trial=mirror(out,f,data)
    assert sha((trial/f.relative_to(out).parent/"writer.f32").read_bytes())==mark
    home=split(h,trial)
    if test=="crosstown":
        import crosstown_read as a
        a.run(home,trial,out,i,arm,phase)
    elif test=="railword":
        import railword_read as a
        a.examine(home,trial,phase,i,arm)
    elif test=="crosstownr":
        import crosstownr_read as a
        a.read(home,trial,i,arm,phase)
    elif test=="routebook":
        import routebook_read as a
        a.run(home,trial,i,arm,phase)
    elif test in ("homeroom","breakwater"):
        if test=="homeroom":import homeroom_read as a
        else:import breakwater_read as a
        a.read(home,trial,i,arm,phase)
    elif test in ("briar","scenecheck","calicor","remnantr","tinker"):
        if test=="tinker":import tinker_read as a
        if test=="remnantr":import remnantr_read as a
        if test=="briar":import briar_read as a
        if test=="scenecheck":import scenecheck_read as a
        if test=="calicor":import calicor_read as a
        local_wire(a.w,f,data)
        if test=="calicor":a.assess(home,i,arm,phase)
        else:a.run(home,i,arm,phase)
    else:raise ValueError(test)
    assert pin(out,group,i,arm)==(f,mark)
    verify(data,mark)


def run(h,out,group,job):
    typ,arm=job.split("/")
    i=int(typ)
    f,mark=pin(out,group,i,arm)
    start=time.monotonic()
    # Read cooperatively on a busy external drive. Recheck against the
    # independently pinned full-length writer, including across all chunks.
    data_blocks=[]
    base=f.stat()
    for at in range(0,SIZE,8<<20):
        with f.open("rb")as reader:
            reader.seek(at)
            data_blocks.append(reader.read(min(SIZE-at,8<<20)))
        time.sleep(.04)
    assert f.stat().st_mtime_ns==base.st_mtime_ns and f.stat().st_size==base.st_size
    data=b"".join(data_blocks)
    del data_blocks
    verify(data,mark)
    print(group,i,arm,"source read seconds",round(time.monotonic()-start,2),mark,flush=True)
    for task in JOBS[group]:
        for phase in ("exam","repeat"):
            cmd=[sys.executable,"-I","-B",str(Path(__file__).resolve()),str(h),str(out),
                 "receive",group,str(i),arm,task,phase]
            subprocess.run(cmd,input=data,check=True)
    print(group,i,arm,"verified after seconds",round(time.monotonic()-start,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    origin,out=map(Path,sys.argv[1:3])
    assert origin==origin.resolve()and out==out.resolve()and origin!=out
    split(origin,out)
    if sys.argv[3]=="receive":
        assert len(sys.argv)==9
        consumer(origin,out,sys.argv[4],int(sys.argv[5]),*sys.argv[6:])
    else:
        assert sys.argv[3]in JOBS and len(sys.argv)>4
        for task in sys.argv[4:]:run(origin,out,sys.argv[3],task)
