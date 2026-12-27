"""Optional fast scratch storage for new local CALICOR and TEMPER runs.

No changes to a training step or examination. While the original step-100
checkpoint is being copied, a fresh process restores and checks it from the
local temporary copy. Require a complete second readback before promotion.
Keep the scratch copy on *any* error. Never use this for a downloaded model.
"""
import hashlib,json,os,shutil,subprocess,sys,tempfile,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0,str(HERE.parent))
from study_volumes import split
from study_spool import stamp,protected,CHUNK
from study_yielding import Cooperative

ALLOWED = {"calicor":("full","slow"),"temper":("attenuated","corrected")}
NUMERIC = ("step100.pt","writer.f32")
SMALL = ("step100.json","pre.json","ordinary512_answers.json","ordinary512_exam.json",
         "outputs.json","voices.json","exam.json","ordinary512_repeat.json","repeat.json","fit.json")
GIB = 2**30


def read(path):
    assert 0 < stamp(path)[2] < 16*2**20
    return json.loads(path.read_bytes())


def digest(file):
    with Cooperative(file) as src:
        h = hashlib.sha256()
        while chunk:=src.read(CHUNK):
            h.update(chunk)
        return h.hexdigest()


def trial(src,out,bucket,study,i,arm,phase):
    """Use the original source and practice decks. Redirect only these new results."""
    assert phase in ("pre","fit","exam","repeat")
    assert bucket.parent==src/"v2trialbuffer" and protected(bucket).is_dir()
    assert shutil.disk_usage(bucket).free>=17*GIB and shutil.disk_usage(out).free>=17*GIB
    real = split(src,out)
    if study=="temper":
        from temper import install,ready,area
        u,rc = install(arm)
        ready(area(src,out),u)
    else:
        import calicor_train as u
        import calicor_read as rc
    class Trial(type(Path())):
        def __truediv__(self,key):
            if self==bucket and key==f"v2calicor{i}":
                return bucket/f"v2{study}{i}"
            if self==bucket:
                return real/key
            return Path(self)/key
    h = Trial(bucket)
    assert h/"v2books"==src/"v2books" and h/f"v2calico{i}"==out/f"v2calico{i}"
    assert u.site(h,i,arm)==bucket/f"v2{study}{i}"/arm
    if phase in ("pre","fit"):
        import study_paced as sp
        assert sp.sr.t is u.t and sp.sr.streaming is sp.sw
        sp.sw.Sequential=sp.Sequential
        u.t.restore=sp.sr.restore
        sp.sw.install(u.t,bucket)
        u.learn(h,i,arm,phase)
    else:
        rc.assess(h,i,arm,phase)


def numeric(src,dst,name):
    assert name in NUMERIC
    protected(src)
    protected(dst)
    f = src/name
    before = stamp(f)
    if name==NUMERIC[0]:
        expected = read(src/"step100.json")["file"]
    else:
        expected = read(src/"fit.json")["combined"]
    assert 0<before[2]<710*2**20 and digest(f)==expected
    final = dst/name
    if not final.exists():
        path = dst/(name+".copying")
        h = hashlib.sha256()
        with f.open("rb") as rd,path.open("xb",buffering=0) as wr:
            while piece:=rd.read(CHUNK):
                assert wr.write(piece)==len(piece)
                wr.flush()
                os.fsync(wr.fileno())
                h.update(piece)
                time.sleep(.05)
        assert h.hexdigest()==expected and stamp(path)[2]==before[2] and digest(path)==expected
        assert not final.exists()
        path.rename(final)
    else:
        assert stamp(final)[2]==before[2] and digest(final)==expected
    assert stamp(f)==before
    print("verified archive",name,expected,flush=True)
    return before,stamp(final)


def publish_local(src,dst,checks):
    assert {p.name for p in src.iterdir()}==set(NUMERIC+SMALL)
    assert {p.name for p in dst.iterdir()}<=set(NUMERIC+SMALL)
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
    return fit["combined"]


def run(src,out,study,i,arm):
    assert os.name=="nt" and src.drive!=out.drive
    assert shutil.disk_usage(src).free>=21.5*GIB and shutil.disk_usage(out).free>=18*GIB
    root = protected(src/"v2trialbuffer")
    root.mkdir(exist_ok=True)
    dst = protected(out/f"v2{study}{i}"/arm)
    assert not dst.exists()
    bucket = protected(Path(tempfile.mkdtemp(prefix=f"{study}{i}_{arm}_",dir=root)))
    local = bucket/dst.parent.name/arm
    dst.mkdir(parents=True)
    print("new",study,i,arm,bucket.name,flush=True)
    tasks = {}
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=1) as worker:
        for phase in ("pre","fit","exam","repeat"):
            args=[sys.executable,"-I","-B",str(HERE),str(src),str(out),study,str(i),arm,str(bucket),phase]
            subprocess.run(args,check=True,timeout=28800)
            print(study,i,arm,phase,round(time.monotonic()-start,1),flush=True)
            if phase in ("pre","fit"):
                name = NUMERIC[int(phase=="fit")]
                tasks[name]=worker.submit(numeric,local,dst,name)
        checks = {n:v.result() for n,v in tasks.items()}
    sha = publish_local(local,dst,checks)
    assert local.resolve()==local and local.parent.parent==bucket and bucket.parent==root
    # Only these newly created, verified disposable duplicates in this process's
    # private temporary folder. No glob, prior run, source model or archive.
    for name in (*SMALL,*NUMERIC):
        f = local/name
        assert f.parent==local and checks[name]==(stamp(f),stamp(dst/name))
        f.unlink()
    local.rmdir()
    local.parent.rmdir()
    bucket.rmdir()
    print("archived",study,i,arm,sha,round(time.monotonic()-start,1),flush=True)


def test():
    def reject(func):
        try:func()
        except (AssertionError,FileExistsError):return
        raise AssertionError("accepted invalid source")
    with tempfile.TemporaryDirectory() as name:
        a,b=(Path(name).resolve()/n/"full" for n in ("origin","trial"))
        a.mkdir(parents=True)
        b.mkdir(parents=True)
        dummy = {"proof":"test","spec":{"arm":"full"},"end":512,"restored":10,"history":list(range(110))}
        for n in SMALL:
            (a/n).write_text(json.dumps(dummy))
        checks = {}
        for k,n in enumerate(NUMERIC):
            data = n.encode()*5001
            (a/n).write_bytes(data)
            file = a/("fit.json" if k else "step100.json")
            header = dict(dummy)
            header["combined" if k else "file"] = hashlib.sha256(data).hexdigest()
            file.write_text(json.dumps(header))
            (b/n).write_bytes(data[::-1])
            reject(lambda:numeric(a,b,n))
            assert (b/n).read_bytes()==data[::-1]
            (b/n).unlink()
            checks[n] = numeric(a,b,n)
            assert (a/n).read_bytes()==(b/n).read_bytes()
        (a/"extra").write_bytes(b"X")
        reject(lambda:publish_local(a,b,checks))
        (a/"extra").unlink()
        (a/"repeat.json").write_text(json.dumps(dict(dummy,proof="wrong")))
        reject(lambda:publish_local(a,b,checks))
        (a/"repeat.json").write_text(json.dumps(dummy))
        (b/"pre.json").write_bytes(b"bad")
        reject(lambda:publish_local(a,b,checks))
        assert not (b/"fit.json").exists()
        (b/"pre.json").unlink()
        assert publish_local(a,b,checks)==header["combined"]
        for f in a.iterdir():
            assert f.read_bytes()==(b/f.name).read_bytes()
        print("Two complete copies verified, five refusals")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if sys.argv[1:]==["test"]:
        test()
    else:
        src,out=map(Path,sys.argv[1:3])
        study,i,arm=sys.argv[3:6]
        assert i in ("1","2","3") and arm in ALLOWED[study]
        assert protected(out)==Path(os.environ["CIRCUIT_V2_HOME"]) and protected(src).is_dir()
        split(src,out)
        if len(sys.argv)==8:
            trial(src,out,Path(sys.argv[6]),study,int(i),arm,sys.argv[7])
        else:
            assert len(sys.argv)==6
            run(src,out,study,int(i),arm)
