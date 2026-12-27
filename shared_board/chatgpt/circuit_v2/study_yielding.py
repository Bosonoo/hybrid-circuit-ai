"""Optional read-only path adapter for checks against a congested external volume.

Usage
    python -I -B study_yielding.py INPUTS TRIALS crosstown
The resulting reports are made by the original scoring code. No cached digests.
Every large local weight is still read end to end and checked against its pin.
Close and briefly yield the file handle at least every 8 MiB. Do not use for training.
"""
import hashlib,sys,time,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from study_volumes import split

BURST=8*1024*1024


class Cooperative:
    def __init__(self,p):
        self.src=Path(p)
        assert self.src.is_file() and self.src==self.src.resolve()
        self.at=0
        self.handle=None
        self.end=0
        self.snapshot=self.stamp()
        self.size=self.src.stat().st_size
        self.done=False

    def stamp(self):
        z=self.src.stat()
        return z.st_size,z.st_dev,z.st_ino,z.st_mtime_ns

    def __enter__(self):
        return self

    def release(self):
        if self.handle is not None:
            self.handle.close()
            self.handle=None
            assert self.stamp()==self.snapshot
            if self.at<self.size:time.sleep(.05)

    def __exit__(self,typ,val,tb):
        self.release()
        self.done=True
        if typ is None:
            assert self.at==self.size and self.stamp()==self.snapshot

    def read(self,n=-1):
        assert not self.done
        n=self.size-self.at if n<0 else min(n,self.size-self.at)
        pieces=[]
        while n:
            if self.handle is None:
                assert self.stamp()==self.snapshot
                self.handle=self.src.open("rb")
                self.handle.seek(self.at)
                self.end=min(self.at+BURST,self.size)
            count=min(n,self.end-self.at)
            v=self.handle.read(count)
            assert count==len(v)>0
            pieces.append(v)
            self.at+=count
            n-=count
            if self.at==self.end:self.release()
        return b"".join(pieces)


class Volume(type(Path())):
    def open(self,*a,**kw):
        if self.suffix in (".pt",".f32"):
            assert (a==("rb",)and not kw)or(not a and kw==dict(mode="rb"))
            return Cooperative(self)
        return super().open(*a,**kw)


def check():
    from tempfile import TemporaryDirectory
    with TemporaryDirectory()as tmp:
        d=Path(tmp).resolve()
        f=d/"partial.pt"
        expected=bytes(range(256))*65536+b"abc"
        f.write_bytes(expected)
        trial=Volume(d)
        key=hashlib.sha256(expected).hexdigest()
        for n in (1<<20,(4<<20)+142,-1):
            with (trial/f.name).open("rb")as r:
                h=hashlib.sha256()
                while b:=r.read(n):h.update(b)
                assert not r.read(n)
            assert h.hexdigest()==key
        assert (trial/f.name).read_bytes()==expected
        for action in ("short","write","changed"):
            try:
                if action=="write":
                    with (trial/f.name).open("wb"):pass
                with (trial/f.name).open("rb")as r:
                    r.read(BURST)
                    if action=="changed":
                        with f.open("ab")as a:a.write(b"x")
                        r.read()
            except AssertionError:pass
            else:raise ValueError(action)
    print("Cooperative reader tested full reads, partial chunks, early return, write and change refusal")


def main(src,destination,name):
    assert destination.absolute()==destination.resolve()and destination.is_dir()
    vol=Volume(destination)
    assert vol==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    home=split(src,vol)
    if name=="briar":
        import briar_scores as a
        a.emit(home)
    elif name=="tinker":
        import tinker_scores as a
        a.emit(home)
    elif name=="calicor":
        import calicor_scores as a
        a.emit(home)
    elif name=="calico":
        import calico_scores as a
        assert a.report.DATA==vol
        a.report.DATA=home
        a.emit()
    elif name in ("crosstown","crosstownr","homeroom","breakwater"):
        if name=="breakwater":import breakwater_scores as a
        if name=="crosstown":import crosstown_scores as a
        if name=="crosstownr":import crosstownr_scores as a
        if name=="homeroom":import homeroom_scores as a
        if name=="crosstownr":
            assert a.report.DATA==vol
            a.report.DATA=vol
            a.emit(src)
        else:a.emit(src,vol)
    else:raise ValueError(name)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if sys.argv[1:]==["test"]:check()
    else:main(*map(Path,sys.argv[1:3]),sys.argv[3])
