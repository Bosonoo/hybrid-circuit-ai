"""PASTPAGE. Short, genuine continuity fixture. No stored feedback used to respond."""
from pathlib import Path
import sys
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pastpage_open as run


@torch.no_grad()
def test(h,a,i):
    assert sys.flags.isolated and not sys.flags.optimize
    run.config(h,a,i)
    actors,tiles=run.actors(h,a,i)
    author=actors["own"]
    j,d=2,0
    row=run.task.c.row(j,d)
    first=author.birth()._replace(rng=run.old.initialize(run.task.c.stream(i,j,d)))
    end,doc,text,actions,r=run.perform(author,tiles,row,"intro",(first,None),"")
    assert run.fingerprint(first)==r["before"]
    xy,literal=run.replay_scene(tiles,row,"intro",None,"",actions,r,text)
    assert doc==literal and end is not None and end[1]==xy
    path=run.old.folder(h,a,i)/"visit2_0_intro.json"
    _,previous,base=run.collect(path,row)
    result=run.audit(author.desk,end,row["intro"],doc)
    print("short",len(doc),len(actions),int(text==previous),int(np.array_equal(actions,base)),result,flush=True)
    assert text==previous and np.array_equal(actions,base)
    assert result["sealed"] and result["equal"] and result["currents"]
    k=author.desk.slow.width
    clear,cursor=run.fork(end,"erased",k)
    intact=run.fork(end,"intact",k)
    assert intact is end and cursor==xy and run.fingerprint(end[0])==r["review"]
    span=run.cell.SPAN
    def voltage(page):
        return run.unpack(page.language[-1][0][:-span],author.desk.slow)
    hdr,bank=voltage(end[0])
    other,absent=voltage(clear)
    assert torch.equal(hdr,other) and torch.equal(bank.volts,absent.volts) and not absent.values.any()
    after,_,_,_,move=run.perform(author,tiles,row,"edit",end,doc)
    assert after is not None and move["before"]==r["review"]
    assert after[0].language[-1][0].numel()==author.desk.net.dim
    print("owner update",move["ticks"],move["submitted"],move["wrong"])


if __name__=="__main__":
    test(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
