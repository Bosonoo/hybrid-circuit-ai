"""Independent post-delivery exams using the optional second verified local weight copy.

Use after BOTH copies have been checked in full. Keep the complete canonical
study and every new report on TRIALS. Only read the duplicate flat parameter
file when both receipts match exactly. Recheck length, SHA-256 and source
stamps on every read. No mapping of code, tests, requests or output paths.

python -I -B study_twin.py INPUTS TRIALS DUPLICATE words 1/combined 1/anchor
python -I -B study_twin.py INPUTS TRIALS DUPLICATE all 2/whole
python -I -B study_twin.py INPUTS TRIALS DUPLICATE story 2/short 2/fixed
python -I -B study_twin.py INPUTS TRIALS DUPLICATE long 2/joint
python -I -B study_twin.py INPUTS TRIALS DUPLICATE score wayfarer
"""
from pathlib import Path
import json,hashlib,sys,time,subprocess,os,re,io
sys.path.insert(0,str(Path(__file__).resolve().parent))
import study_buffer as b
import witness_read as wt
from study_yielding import Volume

PAT=r"v2(?:wayfarer|storyport|breakwater)[123]"


def identity(f):
    s=f.stat()
    assert f.is_file()and not f.is_symlink()and f==f.resolve()
    return (s.st_size,s.st_dev,s.st_ino,s.st_mtime_ns)


def valid(out,fast):
    assert out.is_dir()and fast.is_dir()and out==out.resolve()and fast==fast.resolve()
    assert not fast.is_relative_to(out)and not out.is_relative_to(fast)
    assert not any((x/".git").exists()for x in (out,fast,*out.parents,*fast.parents))


def twin(out,fast,f,n=b.SIZE):
    # f may have come through our own read-only volume adapter.
    a=Path(f)
    stem,arm,leaf=a.relative_to(out).parts
    assert leaf=="writer.f32"and re.fullmatch(PAT,stem)and re.fullmatch("[a-z]+",arm)
    other=fast/stem/arm/leaf
    x,y=[p.with_name("return.json")for p in (a,other)]
    previous=[identity(k)for k in (a,other,x,y)]
    assert previous[0][0]==previous[1][0]==n and 0<previous[2][0]==previous[3][0]<=2**20
    head=x.read_bytes()
    assert head==y.read_bytes()
    spec=json.loads(head)
    digest=spec["whole"]
    assert re.fullmatch("[0-9a-f]{64}",digest)and spec["files"][leaf]==[n,digest]
    raw=other.read_bytes()
    b.verify(raw,digest,n)
    assert previous==[identity(k)for k in (a,other,x,y)]
    return raw


def volume(out,fast):
    class Secondary(Volume):
        def open(self,*a,**kw):
            if self.name=="writer.f32"and re.fullmatch(PAT,self.parent.parent.name):
                alt=fast/self.relative_to(out)
                if alt.exists():
                    assert (a==("rb",)and not kw)or(not a and kw==dict(mode="rb"))
                    return io.BytesIO(twin(out,fast,self))
            return super().open(*a,**kw)
    return Secondary(out)


def exam(src,out,fast,study,job):
    n,a=job.split("/")
    assert n in ("1","2","3")and re.fullmatch("[a-z]+",a)
    i=int(n)
    start=time.monotonic()
    if study=="long":
        def pin():return b.pin(out,"breakwater",i,a)
        cmds=[("study_buffer",["receive","breakwater",n,a,"breakwater"])]
    elif study=="story":
        import storyport_read as s
        def pin():
            f,doc=s.placement(out,i,a)
            return f,doc["whole"]
        cmds=[("storyport_read",["receive",n,a,k])for k in s.suite(i,a)]
    else:
        assert study in ("all","detail","words")
        def pin():return wt.spot(out,study,i,a)
        cmds=list(wt.command_list(study,i,a))
    f,mark=pin()
    raw=twin(out,fast,f)
    b.verify(raw,mark)
    for module,params in cmds:
        for phase in ("exam","repeat"):
            program=Path(__file__).with_name((module or "witness_read")+".py")
            args=[*params,phase]
            if module is None:args.extend([n,a])
            subprocess.run([sys.executable,"-I","-B",str(program),str(src),str(out),*args],
                           input=raw,check=True,timeout=7200)
            b.verify(raw,mark)
            assert pin()==(f,mark)
            print("TWIN",job,module,phase,round(time.monotonic()-start,1),flush=True)


def score(src,out,fast,name):
    work=volume(out,fast)
    if name in ("briar","tinker"):
        import storyport_scores as module
        module.emit(b.split(src,work),name)
    elif name=="wayfarer":
        import wayfarer_scores as module
        module.emit(src,work,False)
    elif name=="breakwater":
        import breakwater_scores as module
        module.emit(src,work)
    else:raise ValueError(name)


def test():
    import tempfile
    with tempfile.TemporaryDirectory()as t:
        out=Path(t).resolve()/"out"
        fast=out.with_name("second")
        sub=Path("v2wayfarer1")/"combined"/"writer.f32"
        a,c=(x/sub for x in (out,fast))
        text=b"unit trial"
        h=hashlib.sha256(text).hexdigest()
        desc=json.dumps(dict(whole=h,files={a.name:[len(text),h]})).encode()
        for k in (a,c):
            k.parent.mkdir(parents=True)
            k.write_bytes(text)
            k.with_name("return.json").write_bytes(desc)
        valid(out,fast)
        assert twin(out,fast,a,len(text))==text
        def reject():
            try:twin(out,fast,a,len(text))
            except (ValueError,AssertionError):return
            raise ValueError("invalid copy accepted")
        c.write_bytes(text[::-1])
        reject()
        c.write_bytes(text)
        c.with_name("return.json").write_bytes(desc[::-1])
        reject()
        c.with_name("return.json").write_bytes(desc)
        a.write_bytes(text[:-1])
        reject()
        x=volume(out,fast)/sub
        try:x.open("wb")
        except AssertionError:pass
        else:raise ValueError("write")
        assert a.read_bytes()==text[:-1]
        other=x.with_name("extra.json")
        other.write_bytes(desc)
        assert a.with_name(other.name).read_bytes()==desc and not c.with_name(other.name).exists()
        print("Secondary read checks passed. Reject corrupt bytes, receipt, length and writes.")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if sys.argv[1:]==["test"]:test()
    else:
        src,out,fast=map(Path,sys.argv[1:4])
        assert src.resolve()==src and src!=out and src!=fast
        assert Path(os.environ["CIRCUIT_V2_HOME"])==out
        valid(out,fast)
        b.split(src,out)
        assert len(sys.argv)>5
        if sys.argv[4]=="score":
            assert len(sys.argv)==6
            score(src,out,fast,sys.argv[5])
        else:
            for job in sys.argv[5:]:exam(src,out,fast,sys.argv[4],job)
