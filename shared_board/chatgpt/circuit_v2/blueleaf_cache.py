"""BLUELEAF. Stage only the reviewed binary streams and receipts on stable local storage."""
import sys,shutil,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import blueleaf_schedule as d


def stage(outer,home,inside,arm):
    assert arm in d.FILES
    rec=d.src.release(home/"v2blueleaf"/(arm+".json"))
    assert rec["name"]==arm
    src=d.src.private(outer)
    base=d.src.private(inside.parent)
    assert inside.name=="blueleaf-checked-v3" and not inside.is_symlink()
    assert base!=src and shutil.disk_usage(base).free>=18*2**30
    inside.mkdir(exist_ok=True)
    dst=d.src.private(inside)
    assert dst.parent==base and src!=dst and home not in dst.parents
    names=["ready.json","selection.json","tokens.bin","table.bin"]
    names.extend(p+str(i)+".json" for i in (1,2,3) for p in ("stream","lanes"))
    files=[Path(arm)/"verified.json"]+[Path("bpe_"+arm)/v for v in names]
    size=0
    for q in files:
        a=src/q
        f=dst/q
        assert a.resolve()==a and f.resolve()==f
        f.parent.mkdir(exist_ok=True)
        if not f.exists():
            temp=f.with_suffix(f.suffix+".part"+str(os.getpid()))
            with a.open("rb")as x,temp.open("xb")as y:
                shutil.copyfileobj(x,y,1<<20)
                y.flush()
                os.fsync(y.fileno())
            assert temp.stat().st_size==a.stat().st_size
            temp.rename(f)
        size+=f.stat().st_size
    m=d.pages.manifest(dst,arm)
    selection=d.proofs(dst,arm)
    assert d.seal(m)==rec["material"] and d.seal(selection)==rec["selection"]
    for i in range(1,4):
        stream,layout=d.course(dst,arm,i)
        assert layout["summary"]["visits"]==rec["counts"]["train"]
    print(arm,len(files),size,rec["material"],rec["selection"],flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for arm in sys.argv[4:]:stage(*map(Path,sys.argv[1:4]),arm)
