"""Local BLUECHAT storage option. No new downloads, data or course settings.

python -I -B study_chatcache.py test
python -I -B study_chatcache.py INPUTS TRIALS PRIVATECOURSE 1 audit
python -I -B study_chatcache.py INPUTS TRIALS PRIVATECOURSE 1 1

Last argument is 'audit' or a limit on the number of the original blocks.
The existing plateau, thermal and storage safeguards still apply.
"""
from pathlib import Path
from contextlib import contextmanager
import hashlib,sys,time,shutil,io
sys.path.insert(0,str(Path(__file__).resolve().parent))
import study_volumes as vol
from study_yielding import Cooperative
SIZES={"tokens.bin":278416488,"table.bin":6141120}
LIMIT=300<<20


def key(p):
    a=p.stat()
    return a.st_size,a.st_dev,a.st_ino,a.st_mtime_ns


def read_local(d,sizes):
    assert d==d.resolve() and d.is_dir() and not any((u/".git").exists()for u in (d,*d.parents))
    assert set(sizes)==set(SIZES) and 0<sum(sizes.values())<=LIMIT
    snapshot={d/file:key(d/file)for file in sizes}
    blocks={}
    for p,stat in snapshot.items():
        assert p==p.resolve()and p.is_file()and 0<sizes[p.name]==stat[0]
        # Round-trip through an anonymous immutable bytes object. No new disk copies.
        with Cooperative(p)as fp:
            blocks[p]=fp.read()
            assert len(blocks[p])==stat[0]

    class Pages(type(Path())):
        def open(self,*args,**kw):
            if self not in blocks:return super().open(*args,**kw)
            assert args==("rb",)and not kw
            assert key(self)==snapshot[self]
            return io.BytesIO(blocks[self])

    def check():
        assert all(key(p)==stat and p==p.resolve()for p,stat in snapshot.items())
    check()
    return Pages(d),blocks,check


@contextmanager
def held(pages,folder,buffers):
    import numpy as np
    original=pages.rootdir,pages.bank,pages.records
    def root(d,s):
        candidate=original[0](d,s)
        return folder if candidate==folder else candidate
    def bank(d):
        if d!=folder:return original[1](d)
        return np.frombuffer(buffers[d/"tokens.bin"],dtype="<u2")
    def records(d):
        if d!=folder:return original[2](d)
        return np.frombuffer(buffers[d/"table.bin"],dtype="<u8").reshape(-1,pages.WIDTH)
    pages.rootdir,pages.bank,pages.records=root,bank,records
    try:yield
    finally:pages.rootdir,pages.bank,pages.records=original


def test():
    from tempfile import TemporaryDirectory
    from types import SimpleNamespace
    import numpy as np
    with TemporaryDirectory()as path:
        root=Path(path).resolve()
        a=np.arange(500001,dtype="<u2")
        b=np.arange(490,dtype="<u8").reshape(-1,10)
        for x,f in zip((a,b),SIZES,strict=True):(root/f).write_bytes(x.tobytes())
        sizes=dict(zip(SIZES,(a.nbytes,b.nbytes),strict=True))
        folder,buffers,check=read_local(root,sizes)
        pages=SimpleNamespace(rootdir=lambda a,b:a,WIDTH=10,bank=None,records=None)
        with held(pages,folder,buffers):
            assert pages.rootdir(root,"chat")==root
            for v,q,f in ((a,pages.bank(root),"tokens.bin"),(b,pages.records(root),"table.bin")):
                assert not q.flags.writeable and np.array_equal(v,q)
                with (folder/f).open("rb")as src:assert hashlib.file_digest(src,"sha256").digest()==hashlib.sha256(v).digest()
                try:
                    with (folder/f).open("wb"):pass
                except AssertionError:pass
                else:raise ValueError("write allowed")
            check()
        assert pages.bank is None and pages.records is None
        with (root/"tokens.bin").open("ab")as dest:dest.write(b"x")
        try:check()
        except AssertionError:pass
        else:raise ValueError("change missed")
    print("BLUECHAT pages, precision, dimensions, checksum, immutability and replacement checks passed")


def run(origin,out,private,i,limit):
    import blueleaf_schedule as s
    assert i in (1,2,3)and (limit=="audit"or 0<int(limit)<=60)
    assert all(q==q.resolve()for q in (origin,out,private))
    assert shutil.disk_usage(out).free>=17*2**30
    start=time.monotonic()
    vol.split(origin,out)
    folder=s.pages.rootdir(private,"chat")
    assert all((folder/f).is_file()for f in (f"lanes{i}.json",f"stream{i}.json","ready.json","selection.json"))
    local,raw,check=read_local(folder,SIZES)
    with held(s.pages,local,raw):
        manifest,rows,bank=s.read(private,"chat")
        assert len(bank)*2==SIZES["tokens.bin"]and rows.shape==(manifest["rows"],10)
        assert not rows.flags.writeable and not bank.flags.writeable
        assert hashlib.sha256(bank).hexdigest()==manifest["pieces"]
        assert hashlib.sha256(rows).hexdigest()==manifest["table"]
        course,layout=s.course(private,"chat",i,False)
        proof=course.verify()
        assert proof==layout["summary"] and proof["visits"]==72060
        check()
        print("BLUECHAT",i,proof["visits"],proof["windows"],proof["labels"],proof["digest"],
              "seconds",round(time.monotonic()-start,1),flush=True)
        if limit!="audit":
            vol.act(origin,out,"bluechat","block",[str(private),str(i),limit])
            check()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if sys.argv[1:]==["test"]:test()
    else:
        assert len(sys.argv)==6
        run(*map(Path,sys.argv[1:4]),int(sys.argv[4]),sys.argv[5])
