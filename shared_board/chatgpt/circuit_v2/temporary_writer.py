"""Temporary byte cache for repeated independent exams of the returned large writers.

This machine reads some local volumes at about 1 MB/s. Build a dedicated,
size-limited cache in the private input area to overlap a linear read with
training. Pin the original path, header and float hash and check the private
copy again on use via study_twin. No changes to the authoritative trial area.
"""
from pathlib import Path
import hashlib,json,os,re,shutil,sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import study_buffer as base

VALID={"breakwater":("even","settle","joint","tight"),"wayfarer":("varied","single","combined","anchor")}
MAX=2700*2**20
ROOT="v2readingcache27"


def sha(path):
    with path.open("rb")as reader:return hashlib.file_digest(reader,"sha256").hexdigest()


def ident(path):
    assert path==path.resolve()and path.is_file()
    st=path.stat()
    return st.st_size,st.st_mtime_ns,st.st_dev,st.st_ino


def origin(out,task,i,a,n):
    assert i in (1,2,3)and a in VALID[task]
    folder=out/f"v2{task}{i}"/a
    header=folder/"return.json"
    src=folder/"writer.f32"
    metadata=(ident(header),ident(src))
    assert metadata[1][0]==n and 0<metadata[0][0]<(1<<20)
    mark=header.read_bytes()
    doc=json.loads(mark)
    h=doc["whole"]
    assert re.fullmatch("[a-f0-9]{64}",h)and doc["files"]["writer.f32"]==[n,h]
    return metadata,src,mark,h


def prepare(home,out,task,i,a,n=base.SIZE,verify_only=False):
    assert home!=out and not any(x.is_relative_to(y)for x,y in ((home,out),(out,home)))
    for p in home,out:
        assert p==p.resolve()and p.is_dir()and not any((x/".git").exists()for x in (p,*p.parents))
    root=home/ROOT
    info=origin(out,task,i,a,n)
    meta,src,mark,h=info
    d=root/src.relative_to(out).parent
    assert root.resolve()==root and d.resolve()==d and d.is_relative_to(root)
    start=time.monotonic()
    def check(path):
        assert path.resolve()==path and path.is_relative_to(root)
    dest=d/src.name
    ticket=d/"return.json"
    scratch=d/"partial.tmp"
    for p in (ticket,scratch,dest):check(p)
    if not verify_only:
        assert shutil.disk_usage(home).free>35*2**30
        current=sum(p.stat().st_size for p in root.rglob("*")if p.is_file())
        assert current+(0 if dest.exists()else n)+len(mark)<=MAX
        d.mkdir(parents=True,exist_ok=True)
        if not ticket.exists():
            with ticket.open("xb")as f:f.write(mark)
        assert ticket.read_bytes()==mark
        if not dest.exists():
            if not scratch.exists():
                digest=hashlib.sha256()
                with src.open("rb")as inp,scratch.open("xb")as active:
                    left=n
                    while left:
                        q=inp.read(min(left,2<<20))
                        if not q:raise EOFError("short read")
                        digest.update(q)
                        written=active.write(q)
                        assert written==len(q)
                        left-=len(q)
                        if left and not left%(64<<20):assert shutil.disk_usage(home).free>30*2**30
                    assert inp.read(1)==b""
                    active.flush()
                    os.fsync(active.fileno())
                assert digest.hexdigest()==h
            assert ident(scratch)[0]==n and sha(scratch)==h
            assert origin(out,task,i,a,n)==info and not dest.exists()
            # A new name in this one private folder. Never replace any actual file.
            assert os.name=="nt"
            scratch.rename(dest)
    assert ident(dest)[0]==n and sha(dest)==h
    assert ticket.read_bytes()==mark and origin(out,task,i,a,n)==info
    print(task,i,a,n,h[:16],round(time.monotonic()-start,2),flush=True)
    return dest


def test():
    import tempfile
    with tempfile.TemporaryDirectory()as folder:
        home,out=(Path(folder).resolve()/v for v in ("input","out"))
        home.mkdir()
        original=out/"v2breakwater3"/"even"/"writer.f32"
        original.parent.mkdir(parents=True)
        raw=b"synthetic"*71
        original.write_bytes(raw)
        pos=original.with_name("return.json")
        x=sha(original)
        doc=dict(whole=x,files={original.name:[len(raw),x]})
        pos.write_text(json.dumps(doc))
        def check():return prepare(home,out,"breakwater",3,"even",len(raw))
        def reject():
            try:check()
            except AssertionError:return
            raise ValueError()
        copy=check()
        assert check()==copy
        copy.write_bytes(raw[::-1])
        reject()
        assert copy.read_bytes()==raw[::-1]
        copy.write_bytes(raw)
        pos.write_text(json.dumps(doc)+" ")
        reject()
        assert original.read_bytes()==raw
        print("Refused a damaged cache entry and a changed header")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize and os.name=="nt"
    if sys.argv[1:]==["test"]:test()
    else:
        home,out=map(Path,sys.argv[1:3])
        verb,task=sys.argv[3:5]
        assert task in VALID and verb in ("prepare","verify")and len(sys.argv)>5
        for tag in sys.argv[5:]:
            i,a=tag.split("/")
            prepare(home,out,task,int(i),a,verify_only=verb=="verify")
