"""Independent tests of frozen hand-off, resets, swaps and absence of labels."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from types import SimpleNamespace
from vignette_cases import deck,jobs,c,PANELS,ARMS,pin
from vignette_cell import Two,Read,B,D,H,Recorder
from vignette_run import observe,DECK,torch
from bridle_cell import Admit
from buckle_cell import Current,Pulse
from twinlamp_cell import Filter
from spotlight_cell import Filter as One
from followspotlive_cell import Focus
from longview_cell import Goal


def check(arm):
    torch.manual_seed(2816331)
    subject=Goal(640,"steady",False)
    old=Focus(subject,One(),"select")
    control=Pulse("bind")
    mod=Admit(control,"quick")
    with torch.no_grad():
        control.last.weight.normal_()
        mod.w.weight.normal_()
    basic=Filter()
    obj=Read(basic,mod,arm)
    if arm=="donor":obj.exchange(True)
    focus=Two(old,obj)
    values=torch.randn(B,20,D)
    live=torch.rand(B,20)>.14
    clear=torch.zeros_like(live)
    clear[:,9]=True
    live[:,9]=False
    brief,mem=obj.initial(B)
    ref=Current(basic,mod)
    result=obj(values,live,clear,(brief,mem.flatten(1)),"both")
    expect=ref(values,live,clear,(brief,mem),"split")
    direct=basic(values,live,clear,(brief[:,:H],mem),"split")
    assert torch.equal(expect[1][1],direct[1][1])
    z,(s,v),g,(r,d)=result
    assert torch.equal(v,direct[1][1].flatten(1))and torch.equal(s,expect[1][0])
    assert torch.equal(g,direct[2])and torch.equal(r,direct[3])
    if arm=="donor":
        assert torch.equal(d,expect[4][torch.arange(B)^1])
        assert torch.equal(z[:,-1],(d[:,-1,:,None]*expect[1][1]).sum(1))
    else:
        assert torch.equal(z,(direct if arm=="full"else expect)[0])
    split=focus.initial(B)
    assert len(split)==6 and split[-1].shape==(B,H+9)and split[-2].shape==(B,2*D)
    # End of an answer cannot change the two readings. A new owner edge must reset.
    tokens=torch.tensor([[1,12,39,41,19,3,2,43,77,3,1,93]]*B)
    u=torch.randn(B,12,640)
    seen=[]
    hook=focus.tap.register_forward_pre_hook(lambda module,args:seen.append(args[0].detach()))
    full,y=focus(u,tokens,split)
    t=seen.pop()
    assert t[:,:5].eq(0).all()and t[:,6].any()and torch.equal(t[:,5],t[:,8])
    assert t[:,10:].eq(0).all()
    parts=[]
    for j in range(12):
        a,split=focus(u[:,j:j+1],tokens[:,j:j+1],split)
        parts.append(a)
        if j==10:assert not split[-1].any()and not split[-2].any()
    hook.remove()
    for before,after in zip((full,t,*y),(torch.cat(parts,1),torch.cat(seen,1),*split),strict=True):
        assert torch.allclose(before,after,atol=2.e-6,rtol=1.e-5)


def lessons(h,i):
    tokenizer=c.Lexicon(h,i)
    for panel in PANELS:
        for k in range(8):
            req=[r[-1][panel][j]for r,j in jobs(k)]
            for s,a,b,*_ in req:c.pack(tokenizer,s,a,b)
    # Test observer reconstructs the live voltages without access to the labels.
    focus=Focus(Goal(640,"steady",False),One(),"select")
    mod=Two(focus,Read(Filter(),Admit(Pulse("bind"),"quick"),"quick"))
    for a,model in (("select",focus),("quick",mod)):
        sensor=Recorder(SimpleNamespace(goal=model),a)
        req=[r[-1]["switch"][j]for r,j in jobs(1)]
        ids=[[1,*tokenizer.ids(q[0]),3]for q in req]
        n=max(map(len,ids))
        tokens=torch.tensor([[0]*(n-len(p))+p for p in ids])
        split=model.initial(B)
        tape=[]
        hook=model.filter.register_forward_hook(sensor)
        for col in range(n):
            _,split=model(torch.randn(B,1,640),tokens[:,col:col+1],split)
            tape.append(sensor.raw.clone())
        hook.remove()
        t=SimpleNamespace(lex=tokenizer,clock=SimpleNamespace(sensor=sensor))
        trace=tokens,torch.stack(tape,1)
        left=list(observe(t,req,"switch",trace))
        right=list(observe(t,[(s,b,a)for s,a,b,*_ in req],"switch",trace))
        for x,y in zip(left,right,strict=True):
            assert x["trace"]==y["trace"]and x["picked"]==y["picked"]and x["mass"]==y["other"]
    print("VIGNETTE",i,"all prompts aligned, swapped targets do not change input traces")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    assert pin(deck())==DECK
    with torch.no_grad():
        for a in ARMS[1:]:check(a)
        if len(sys.argv)>1:
            for i in (1,2,3):lessons(Path(sys.argv[1]),i)
    print("VIGNETTE identical writes and holds, two reads, donor, chunk, reset, release verified")
