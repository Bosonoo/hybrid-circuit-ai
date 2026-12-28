"""Check the practice targets, signed intervention, gradient, clipping and old control parity."""
from pathlib import Path
import io,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from yardarm_fit import cell,fit,Style,fingerprint,pin,COURSE,tasks,teach,torch
from upstage_cell import advance,level,measure,SIZE


def check():
    torch.manual_seed(152405)
    torch.set_num_threads(1)
    for j,pair in enumerate(tasks.D):
        assert pair.count("{0}")==pair.count("{1}")==1
        assert tasks.CHOICE[j]in (0,1)
    for line in tasks.packet(1,17)[::2]:
        assert line[1]in range(3)and line[2]in range(3)
    for k in range(12):
        for line,why,_ in tasks.packet(3,k):
            if why==0:continue
            assert tasks.GOALS[why]in tasks.normalized(line).split()
            for fmt,m in zip(tasks.D,tasks.CHOICE,strict=True):
                for seq in (("story","note"),("note","story")):
                    if line.endswith(fmt.format(*seq)):
                        assert tasks.GOALS[why]==seq[m]
    for i in (1,2,3):assert pin(tasks.course(i))==COURSE[i-1]
    v=torch.rand(12,28357)*1.8-.9
    state=(v,torch.randn(12,64,256),torch.randn(12,224),torch.randn(12,64,64))
    d=v.new_zeros(SIZE)
    d[0]=1.
    axis=(d,torch.tensor(0.))
    v[:,0]=.75
    p=v.new_zeros(12,3)
    p[0::3,0]=1.;p[1::3,1]=1.;p[2::3,2]=1.
    frozen=fingerprint((state,axis,p))
    for mode in tasks.TEST:
        other,data=cell.apply(state,axis,mode,p)
        if mode in ("max","off"):
            prev=advance(state,torch.zeros(len(v)),axis,"immediate"if mode=="max"else "off")
            assert torch.equal(prev[0][0],other[0])
        if mode=="forward":
            assert measure(other)[1::3,0].eq(1.).all()and measure(other)[2::3,0].eq(.75).all()
        if mode=="both":assert measure(other)[:,0].tolist()==[.75,1.,0.]*4
        if mode=="turned":assert measure(other)[:,0].eq(.75).all()
        assert all(torch.equal(a,b)for a,b in zip(state[1:],other[1:],strict=True))
        unpack=lambda x:x[:,:2*SIZE].view(12,12,2,640)[:,:,1]
        assert torch.equal(unpack(other[0]),unpack(v))and torch.equal(other[0][:,2*SIZE:],v[:,2*SIZE:])
        assert data.shape==(12,7)and measure(other).abs().max()<=1.
    assert frozen==fingerprint((state,axis,p))
    net=Style()
    v0=torch.randn(12,9,cell.DIM)
    valid=torch.arange(9)[None,:]<torch.arange(1,13)[:,None]
    xy=(v0,valid)
    labels=p.argmax(1)
    obj=torch.optim.Adam(net.parameters(),lr=.004,foreach=False)
    for k in range(3):
        obj.zero_grad(set_to_none=True)
        z=net(*xy).softmax(1)
        if not k:
            after,data=cell.apply(state,axis,"both",z)
            assert torch.equal(after[0],state[0])and not data[:,4].any()
        cost,_=teach(net,(xy,labels,labels.roll(1)),"plain")
        cost.backward()
        assert (net.receive.weight.grad.count_nonzero()>0)==(k>0)
        assert net.preference.weight.grad.count_nonzero()>0
        obj.step()
    masked=v0.clone()
    masked[~valid]+=90.
    assert torch.equal(net(masked,valid),net(*xy))
    assert not torch.equal(net(*xy),net(*xy,cut=True))
    buf=io.BytesIO()
    torch.save((state,axis,net.state_dict()),buf)
    buf.seek(0)
    u,a,c=torch.load(buf,weights_only=True)
    fresh=Style()
    fresh.load_state_dict(c,strict=True)
    def trial(st,ax,m):return fingerprint(cell.apply(st,ax,"both",m(*xy).softmax(1)))
    assert trial(u,a,fresh)==trial(state,axis,net)
    print("YARDARM courses, parity, isolation, signs, gradient, state and restart passed")


if __name__=="__main__":check()
