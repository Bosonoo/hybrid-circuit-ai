"""WORKVOICE. Preserve the seed-three 192-piece timeout and a sent control."""
from pathlib import Path
import sys,os,tempfile
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import workvoice_run as r
from workvoice_run import y,w


def check(h):
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve() and sys.flags.isolated and not sys.flags.optimize
    src=y.site(h,3)/"pair"
    ref=w.read(src/"replay.json")["proof"]
    assert ref==w.read(src/"exam.json")["proof"]and ref["scripts"]==y.scripts()
    net,pair,receipt=y.system.load(h,3,y.READERS["pair"])
    face=receipt["source"]["earlier"]["face"]
    atlas,stamp=y.desk.surface.atlas(h)
    assert receipt["policy"]==ref["policy"]and ref["atlas"]==stamp
    root=r.site(h,3)
    root.mkdir(exist_ok=True)
    for j,length in enumerate((192,105)):
        key="paired_%02d"%j
        inp=src/(key+".json")
        assert w.digest(inp)==ref["cases"][key]
        scenario=list(r.cases.cases("paired"))[j]
        visit=w.read(inp)
        expected=visit["visits"][2]
        assert expected["submitted"]==j and len(expected["issued"])==length
        with tempfile.TemporaryDirectory(dir=root)as folder:
            results=[]
            for again in (False,True):
                prefix=r.build(net,pair,atlas,face,scenario,visit,Path(folder),key,again)
                results.append(r.examine(net,atlas,face,scenario,visit,prefix,None,again,True))
        first=results[0]
        assert first==results[1]and first["deliberated"]and first["submitted"]==j
        assert first["matched"]==length and first["drafts"]["off"]["ids"]==expected["issued"]
        assert (expected["issued"][-1]==3)==bool(j)
        print("verified",j,length,first["submitted"],flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.no_grad():check(Path(sys.argv[1]).resolve())
