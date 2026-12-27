"""Deliver an already verified study pack directly to slow local storage.

Use only for a new closed-format numeric delivery. Verify the writer again
with the original pack reader before publishing its local completion marker.
No network, training changes, executable payloads, reservations or deletions.
"""
import hashlib, os, re, sys, tempfile, time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from study_spool import protected,stamp,CHUNK,STAGED,PRIMARY,Preview


def read_header(open_once,transient):
    """One read-only request. Retry a transport timeout at most twice."""
    for trial in range(3):
        try:
            raw = open_once()
        except transient as error:
            if str(error)!="ssh timeout" or trial==2:
                raise
            continue
        assert type(raw) is bytes and 0<len(raw)<=8000
        return raw
    raise AssertionError("unreachable")


def durable(file,raw,pulse):
    pulse()
    assert file.resolve()==file and not file.is_symlink()
    assert type(raw) is bytes and raw
    view = memoryview(raw)
    with file.open("xb",buffering=0) as f:
        for at in range(0,len(raw),CHUNK):
            part = view[at:at+CHUNK]
            if f.write(part)!=len(part):
                raise OSError("partial write")
            f.flush()
            os.fsync(f.fileno())
            pulse()
            if len(raw)>CHUNK:
                time.sleep(.04)
    return stamp(file)


def receive(pack,dst,seed,arm,head,get,pulse,reader):
    assert sys.flags.isolated and not sys.flags.optimize and os.name=="nt"
    assert protected(dst).is_dir() and seed in (1,2,3) and arm in pack.ALLOW
    doc=pack.header(head,seed,arm)
    files=doc["files"]
    assert set(pack.NAMES)==set(files) and doc["whole"]==files["writer.f32"][1]
    assert not any((dst/f).exists() for f in (*files,PRIMARY,STAGED))
    status={}
    for name in pack.NAMES:
        assert re.fullmatch("[a-z0-9_]+[.](?:json|f32)",name)
        assert name not in (PRIMARY,STAGED)
        size,digest=files[name]
        assert re.fullmatch("[0-9a-f]{64}",digest) and 1<=size<=4*pack.COUNT
        data=get(name,size,digest)
        assert type(data) is bytes and len(data)==size and hashlib.sha256(data).hexdigest()==digest
        if name.endswith(".json"):
            pack.safeobj(data)
        status[name]=durable(dst/name,data,pulse)
        del data
    status[STAGED]=durable(dst/STAGED,head,pulse)
    check=reader(Preview(dst,set(files)))
    assert pack.verify(check,seed,arm)==doc
    assert status=={n:stamp(dst/n) for n in status}
    pulse()
    # Windows rename is no-replace. Never exchange a partially validated pack.
    (dst/STAGED).rename(dst/PRIMARY)
    assert (dst/PRIMARY).read_bytes()==head
    return doc


def test():
    count=2**20+1
    source={"writer.f32":b"ABCD"*count,"metadata.json":b"{}"}
    digest=lambda data: hashlib.sha256(data).hexdigest()
    files={k:(len(v),digest(v)) for k,v in source.items()}
    public=dict(files=files,whole=files["writer.f32"][1])
    class Pack:
        COUNT=count
        NAMES=tuple(source)
        ALLOW=("check",)
        @staticmethod
        def header(head,i,a):
            assert (head,i,a)==(b"receipt",1,"check")
            return public
        @staticmethod
        def safeobj(raw):
            assert raw==b"{}"
        @staticmethod
        def verify(view,i,a):
            assert (view/PRIMARY).read_bytes()==b"receipt"
            assert all((view/n).read_bytes()==v for n,v in source.items())
            return public
    def reject(op,kind=AssertionError):
        try:op()
        except kind:return
        raise AssertionError("failed to reject bad return")
    def read():
        if attempts:
            attempts.pop()
            raise OSError("ssh timeout")
        return b"receipt"
    attempts=[1,1]
    head=read_header(read,OSError)
    attempts=[1]*4
    reject(lambda:read_header(read,OSError),OSError)
    assert attempts==[1]
    def halt():
        raise OSError("released")
    reject(lambda:read_header(halt,OSError),OSError)
    with tempfile.TemporaryDirectory() as d:
        root=Path(d).resolve()
        ok,bad,stop,rot=[root/a for a in ("ok","bad","stop","rot")]
        for x in (ok,bad,stop,rot):x.mkdir()
        calls=[]
        def one(folder,fn=lambda k,n,h:source[k],pulse=lambda:calls.append(1),reader=lambda p:p):
            return receive(Pack,folder,1,"check",head,fn,pulse,reader)
        assert one(ok)==public and len(calls)>=8
        reject(lambda:one(ok))
        reject(lambda:one(bad,lambda k,n,h:b"X"+source[k][1:]))
        reject(lambda:one(stop,pulse=halt),OSError)
        def damaged(view):
            path=view/"writer.f32"
            # Damage only a newly created synthetic test fixture.
            with path.open("r+b") as f:f.write(b"x")
            return view
        reject(lambda:one(rot,reader=damaged))
        assert all(not (f/PRIMARY).exists() for f in (bad,stop,rot))
        assert all((ok/n).read_bytes()==v for n,v in source.items())
    print("Slow-volume receipt passed, bounded retry, no duplicate or unverified promotion")


if __name__=="__main__":
    assert sys.argv[1:]==["test"]
    test()
