"""PAVILION. Check component sources, identical Site and Knee responses, branch ordering and immutability."""
from pathlib import Path
from types import SimpleNamespace
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pavilion_run as r
from pavilion_run import c,torch,read,fingerprint,pr,rows,command,memory as m


def test(h,out,i):
    assert c.seal()==r.SCHEDULE
    z,phrase=r.old.base(h,i)
    assert pr.cell.empty is not None
    stack,meta=m.pa.old.source(h,out,i)
    f,layer,s,reader=stack
    assert z["model"]["reader"]==meta["reader"]==fingerprint(reader.state_dict())
    before,=[u for u in rows("runs","hallpass")if u["arm"]=="before"and u["seed"]==i]
    assert fingerprint(layer.state_dict())==before["model"]
    parent=SimpleNamespace(net=SimpleNamespace(floor=f,threader=layer,switchplate=reader),surface=s)
    r.check(parent)
    word,log=m.pa.update.load(h,i,"full_range",reader)
    cfg,_=m.reference(h,i)
    assert cfg["cfg"]["model"]==fingerprint(word.state_dict())and cfg["cfg"]["file"]==log["mark"]["file"]
    vote,end=command.train.load(h,i,"pairs")
    summary,=[v for v in rows("runs","hallpass")if v["arm"]=="pairs"and v["seed"]==i]
    assert summary["last"]==end["mark"]["file"]and summary["end"]==fingerprint(vote.state_dict())
    assert summary["start"]==fingerprint(layer.vote.state_dict())
    parent.net.switchplate=word
    parent.net.threader=command.train.Receiver(layer.layer,vote)
    assert fingerprint(parent.net.threader.state_dict())==summary["model"]
    r.check(parent)
    for p in c.PANELS:
        blocks=[c.lines(u,p)for u in c.deck()[48:60]]
        for prompts in zip(*blocks,strict=True):
            vals=s.lines(prompts)
            assert not any(t.requires_grad for t in vals)and vals[0].size(0)==12
    print("PAVILION",i,"two contacts, both wires and command controls, 16 cases verified")


if __name__=="__main__":
    m.pa.fit.setup()
    with torch.no_grad():
        for key in sys.argv[3:]:test(Path(sys.argv[1]),Path(sys.argv[2]),int(key))
