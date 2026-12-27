"""Storage adapter only. Read large immutable inputs from their original location.
State, checkpoints, free-space checks and outputs use the writable trial volume.
Old learner and examiner inputs stay subject to the existing SHA checks.
"""
from pathlib import Path
import os,sys,re,gc
sys.path.insert(0,str(Path(__file__).resolve().parent))

# Only direct, immutable prerequisites. Never dispatch unknown or output paths.
SOURCES={"v2books","v2worldschool"}
SOURCES.update(f"v2{kind}{i}"for kind in ("seafoldcourse","seafoldapproved","blueleaf","grover","railpass","returntrip","meetpoint")for i in (1,2,3))


def split(read,write):
    assert read.is_dir() and write.is_dir()
    assert not any((p/".git").exists()for f in (read,write)for p in (f,*f.parents))
    class Volume(type(Path())):
        def __truediv__(self,part):
            if self==write:
                if Path(part).parts[0]in SOURCES and ".." not in Path(part).parts:return read/part
                return write/part
            return Path(self)/part
    home=Volume(write)
    assert Path(home)==write and home/"v2books"==read/"v2books"
    assert home/"v2calico1"==write/"v2calico1" and home/"v2crosstown1"==write/"v2crosstown1"
    return home


def act(source,out,experiment,stage,jobs):
    home=split(source,out)
    if experiment=="meetpointr":
        import meetpointr_run as meet
        meet.torch.set_num_threads(1)
        meet.torch.set_num_interop_threads(1)
        meet.torch.use_deterministic_algorithms(True)
        for value in jobs:
            i,f,a=value.split("/")
            meet.run(home,int(i),f,a,stage)
    elif experiment=="bluechat":
        import bluechat_run as chat
        assert stage=="block" and len(jobs)==3
        SOURCES.update(f"v2{kind}{j}"for j in (1,2,3)for kind in ("bluelift","rootpress"))
        chat.run(Path(jobs[0]),home,int(jobs[1]),stage,int(jobs[2]))
    elif experiment=="calico":
        import calico_train as fit
        import calico_read as examine
        action=dict(pre=fit.learn,fit=fit.learn,exam=examine.examine,repeat=examine.examine)[stage]
        for value in jobs:
            seed,arm=value.split("/")
            action(home,int(seed),arm,stage)
            gc.collect()
            fit.torch.cuda.empty_cache()
    elif experiment=="crosstown":
        import crosstown_read as test
        assert stage in ("exam","repeat")
        for value in jobs:
            seed,arm=value.split("/")
            test.run(home,out,out,int(seed),arm,stage)
            gc.collect()
            test.torch.cuda.empty_cache()
    else:raise ValueError("unknown experiment")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    act(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],sys.argv[4],sys.argv[5:])
