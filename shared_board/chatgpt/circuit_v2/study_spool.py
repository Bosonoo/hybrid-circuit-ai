"""Recover a verified numerical return from two distinct local volumes.

Windows only, with no-replace promotion of the small completion marker. Do not
mark a folder ready until the native pack reader has reverified every just-written
file from the destination disk. The source stays in place. No network or secrets.
"""
import sys,hashlib,time,re,os,shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
CHUNK=4<<20
PRIMARY="return.json"
STAGED="verified-pending.tmp"


def protected(path):
    assert path.is_absolute()and path.resolve()==path and not path.is_symlink()
    assert not any((p/".git").exists()for p in (path,*path.parents))
    return path


def stamp(f):
    assert f.resolve()==f and not f.is_symlink() and f.is_file()
    v=f.stat()
    assert v.st_nlink==1
    return v.st_dev,v.st_ino,v.st_size,v.st_mtime_ns


def copy(f,dest,expected,amount):
    assert re.fullmatch("[0-9a-f]{64}",expected)
    a=stamp(f)
    assert dest.resolve()==dest and f!=dest and amount==a[2]
    if dest.exists():
        assert stamp(dest)[2]==amount
        return
    h=hashlib.sha256()
    with f.open("rb")as src,dest.open("xb")as dst:
        while piece:=src.read(CHUNK):
            h.update(piece)
            assert dst.write(piece)==len(piece)
            dst.flush()
        os.fsync(dst.fileno())
    assert stamp(f)==a and stamp(dest)[2]==amount and h.hexdigest()==expected


class Preview:
    """Same payload paths, temporary header. The original reader checks their contents."""
    def __init__(self,folder,names):
        self.folder=folder
        self.names=names
    def __truediv__(self,n):
        assert n in self.names or n==PRIMARY
        return self.folder/(STAGED if n==PRIMARY else n)


def transfer(pack,src,dst,i,a,receipt):
    assert os.name=="nt" and not sys.flags.optimize
    protected(src)
    protected(dst)
    assert src!=dst and src.is_dir()
    assert i in (1,2,3) and a in pack.ALLOW and src.name==dst.name==a
    assert src.parent.name==dst.parent.name
    doc=pack.verify(src,i,a)
    files=doc["files"]
    assert set(files)==set(pack.NAMES)
    assert doc["whole"]==files["writer.f32"][1]==receipt["hash"] and files==receipt["files"]
    assert all(re.fullmatch("[a-z0-9_]+[.](?:json|f32)",n)for n in files)
    head=src/PRIMARY
    before=stamp(head)
    assert 0<before[2]<=2**20
    message=head.read_bytes()
    assert pack.header(message,i,a)==doc
    if(dst/PRIMARY).exists():
        assert (dst/PRIMARY).read_bytes()==message and stamp(dst/PRIMARY)[2]==len(message)
        assert pack.verify(dst,i,a)==doc
        return doc
    dst.mkdir(exist_ok=True,parents=True)
    protected(dst)
    assert set(v.name for v in dst.iterdir())<=set(files)|{STAGED}
    for name,(size,fingerprint) in sorted(files.items()):
        copy(src/name,dst/name,fingerprint,size)
    staged=dst/STAGED
    copy(head,staged,hashlib.sha256(message).hexdigest(),len(message))
    assert staged.read_bytes()==message and stamp(head)==before
    status={n:stamp(dst/n)for n in (*files,STAGED)}
    assert pack.verify(Preview(dst,set(files)),i,a)==doc
    assert status=={n:stamp(dst/n)for n in status}
    assert not(dst/PRIMARY).exists() and staged.resolve()==staged
    # On Windows this cannot replace a concurrent destination.
    staged.rename(dst/PRIMARY)
    assert stamp(dst/PRIMARY)[2]==len(message)and (dst/PRIMARY).read_bytes()==message
    return doc


def archive(source,trials,group,i,a,receipt):
    import wayfarer_pack,storyport_pack,breakwater_pack
    packs={"wayfarer":wayfarer_pack,"storyport":storyport_pack,"breakwater":breakwater_pack}
    pack=packs[group]
    assert i in (1,2,3)and a in pack.ALLOW
    assert source.drive!=trials.drive and source.is_dir()and trials.is_dir()
    assert shutil.disk_usage(trials).free>21*2**30
    sub=Path(f"v2{group}{i}")/a
    return transfer(pack,source/sub,trials/sub,i,a,receipt)


def test():
    import json,tempfile
    frame=b"retention"*1024
    h=hashlib.sha256(frame).hexdigest()
    doc=dict(whole=h,files={"writer.f32":[len(frame),h]})
    header=json.dumps(doc).encode()
    class Test:
        ALLOW=("one",)
        NAMES=("writer.f32",)
        @staticmethod
        def header(payload,i,a):
            assert payload==header
            return doc
        @staticmethod
        def verify(folder,i,a):
            assert (folder/PRIMARY).read_bytes()==header
            assert (folder/"writer.f32").read_bytes()==frame
            return doc
    with tempfile.TemporaryDirectory()as temp:
        root=Path(temp).resolve()
        src=root/"input"/"trial"/"one"
        src.mkdir(parents=True)
        (src/PRIMARY).write_bytes(header)
        (src/"writer.f32").write_bytes(frame)
        ok=dict(files=doc["files"],hash=h)
        dest=lambda name:root/name/"trial"/"one"
        for bad in ("short","corrupt","changed","receipt","blocked","marker"):
            dst=dest(bad)
            dst.mkdir(parents=True)
            if bad=="short":(dst/"writer.f32").write_bytes(frame[:-1])
            if bad=="corrupt":(dst/"writer.f32").write_bytes(frame[::-1])
            if bad=="marker":(dst/STAGED).write_bytes(header[::-1])
            if bad=="blocked":(dst/"another.txt").write_bytes(frame)
            incoming=dict(ok)
            if bad=="changed":incoming["files"]={}
            if bad=="receipt":incoming["hash"]="0"*64
            try:transfer(Test,src,dst,1,"one",incoming)
            except AssertionError:pass
            else:raise ValueError(bad)
            assert not(dst/PRIMARY).exists()
        for _ in range(2):
            assert transfer(Test,src,dest("good"),1,"one",ok)==doc
            assert (src/PRIMARY).read_bytes()==header and not (dest("good")/STAGED).exists()
        print("Verified return, repeat and six rejection controls")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize and sys.argv[1:]==["test"]
    test()
