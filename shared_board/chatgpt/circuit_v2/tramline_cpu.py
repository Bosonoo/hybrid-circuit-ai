"""TRAMLINE. Small CPU check using the original full writer. No parameter steps."""
from pathlib import Path
from contextlib import nullcontext
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import tramline_engine as e
from tramline_engine import t,w,c,torch
from tramline_read import test
from tramline_scores import letters
from test_tramline_public import summarize


def fixture(home):
    torch.set_num_threads(1)
    source=home/"v2seafoldcourse1"
    info=w.prepare(source,"cpu")
    net=w.build(source,info,"cpu",False).eval().requires_grad_(False)
    assert w.flat(net)==w.PARENTS[0]
    part=net.base.layers[-1].requires_grad_(True)
    assert sum(p.numel()for p in part.parameters())==e.CELLS
    ids=t.b.encoder(home)
    labels=c.stations(ids)
    inputs=torch.tensor(c.pack(ids,0)[:12])
    y=torch.tensor([[labels[z],3]for z in c.labels("decay")[0][:12]])
    original=e.mode
    try:
        e.mode=nullcontext
        batch=e.Batch(net,torch.cat((inputs,y[:,:1]),-1))
        a=batch.forward(True)
        e.tick(a,y,part)
        grads=[p.grad.clone()for p in part.parameters()]
        part.zero_grad(set_to_none=True)
        b=batch.forward(False)
        assert torch.equal(a,b)
        e.tick(b,y,part)
        assert all(torch.equal(v,p.grad)for v,p in zip(grads,part.parameters(),strict=True))
        new=batch.x.clone()
        new[:,-1]=torch.where(new[:,-1]==labels[0],labels[1],labels[0])
        with torch.no_grad():assert torch.equal(a[:,:-1],net(new)[0][:,:-1])
        print("Last-layer outputs and gradients agree. Changed ending isolated.",e.sha(a))
    finally:e.mode=original
    truth=c.labels("decay")[1][:114]
    choices=[labels[k]for k in truth]
    raw=[[u,0,u,0,3,0]for u in choices]
    raw[3][0]=250
    raw[2][1]=1
    raw[1][3]=1
    raw[0][-1]=1
    n=test(raw,choices)
    assert n["raw"]==n["complete"]==112
    def convert(z):
        return letters([-1 if item[z+1]else item[z]for item in raw],labels)
    marks=dict(**n,unmasked=convert(0),masked=convert(2),stops=c.code("x"+"y"*113))
    summarize(marks,truth)
    caught=False
    try:summarize(dict(marks,complete=113),truth)
    except AssertionError:caught=True
    assert caught and w.flat(net)==w.PARENTS[0]
    print("Tie and changed-score guards passed.")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    fixture(Path(sys.argv[1]))
