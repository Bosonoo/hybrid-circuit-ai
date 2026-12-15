"""BN1. Independent questions to the same state. Record every complete reply."""
from pathlib import Path
import argparse
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from binding_book import books,SIZE,PANEL,Codec,SHAPE
from binding_fit import TAGS,NAMES,STEPS,setup,clock,make
from world_exam import checked,answer,pack
from pulse_world import State
from lessons import WORK,save_json

CUT = ("full","links","cells","both")


def modes(k):
    return CUT if k in "PC" else CUT[:1]


@torch.inference_mode()
def trial(net,c,k,book,device,short=False):
    step = 48
    total = step if short else 2*SIZE
    answers = {mode:[] for mode in modes(k)}
    p = net.physical()
    width = SHAPE[k]+1
    assert len(book["x"])==2*SIZE and (2*SIZE)%step==0
    for i in range(0,total,step):
        x = book["x"][i:i+step].to(device)
        q = book["q"][i:i+step].to(device)
        assert q.shape[1]==width
        for mode in answers:
            cut = "" if mode=="full" else mode
            _,v = net.listen(x,params=p,cut=cut)
            assert all(t.isfinite().all() for t in v)
            repeat = State(*(t.repeat_interleave(width,0) for t in v))
            req = q.flatten(0,1).unsqueeze(1)
            z = net(req,repeat,p,cut=cut)[0][:,0]
            assert z.isfinite().all()
            if i==0:
                direct = net(torch.cat((x,q[:,:1]),1),params=p,cut=cut)[0][:,-1]
                torch.testing.assert_close(z[::width],direct,atol=1.e-8,rtol=1.e-7)
                assert z[::width].argmax(-1).equal(direct.argmax(-1))
            answers[mode].extend(answer(c,row) for row in z.argmax(-1).tolist())
    assert all(len(row)==width*total for row in answers.values())
    if not net.live and "links" in answers:
        assert answers["full"]==answers["links"] and answers["both"]==answers["cells"]
    return dict(inputs=book["inputs"],replies={m:pack(v) for m,v in answers.items()})


def check(c,device):
    for s in "123":
        group = books(c,int(s))
    for name in NAMES[:4]:
        net = make(name).to(device).double().eval()
        for k in PANEL:
            trial(net,c,k,group[k],device,True)
        print(name,"held stories, three interventions and direct replay checked",flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names",nargs="+",choices=("check",*NAMES))
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--tag",choices=TAGS)
    a = p.parse_args()
    setup()
    c = Codec()
    if a.names==["check"]:
        check(c,a.device)
    else:
        cache = {}
        for n in a.names:
            if n[1] not in cache:
                cache[n[1]] = books(c,int(n[1]))
            data = cache[n[1]]
            for tag in ([a.tag] if a.tag else TAGS):
                net,_,m = checked(n,c,a.device,tag,make,STEPS)
                net.double()
                panels = {k:trial(net,c,k,data[k],a.device) for k in PANEL}
                save_json(WORK/f"{tag}_{n}_result.json",dict(meta=m,panels=panels),compact=True)
                print(clock(),tag,n,"all seven panels recorded",flush=True)
