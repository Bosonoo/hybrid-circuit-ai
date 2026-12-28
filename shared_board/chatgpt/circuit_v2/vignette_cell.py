"""VIGNETTE. Return the writer's own choice of evidence. No examiner tags here."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from buckle_cell import H,D,torch,nn,Current
from followspotlive_cell import Clock,Focus,Pulse,Author,pack,voltage,WIDTH
from vignette_cases import ARMS

B=12
ADD=D+9
NEW=WIDTH+ADD


class Read(Current):
    def __init__(self,cell,correction,arm):
        super().__init__(cell,correction)
        assert arm in ARMS[1:]
        self.enabled=float(arm!="full")
        self.donor=arm=="donor"
        self.register_buffer("normal",torch.arange(B,device=cell.contact.weight.device),persistent=False)
        self.register_buffer("index",self.normal.clone(),persistent=False)

    def exchange(self,active):
        assert not active or self.donor
        self.index.copy_(self.normal^int(active))

    def controls(self,x,heard,clear,previous,mode,fast=False):
        assert mode=="split"
        z,g,r,_=self.cell.controls(x,heard,clear,previous[:,:H],mode,False)
        correction,extra=self.add(x,heard,previous[:,H:],clear)
        native=(self.cell.read(z)+self.enabled*correction).sigmoid()
        return torch.cat((z,extra),2),g,r,native.index_select(0,self.index)

    def forward(self,x,heard,clear,state,mode,fast=False):
        assert mode=="both"and len(x)==B
        short,flat=state
        z,(s,mem),g,r,d=super().forward(x,heard,clear,(short,flat.reshape(B,2,D)),"split",False)
        return z,(s,mem.flatten(1)),g,(r,d)


class Two(Focus):
    def __init__(self,old,reader):
        # Reuse the actual trained modules. No second writer or duplicated path.
        nn.Module.__init__(self)
        for k in ("lag","contacts","update","attend","send","tap","speed","method","mode","fast","decay"):
            setattr(self,k,getattr(old,k))
        assert self.method=="both"
        self.filter=reader

    def initial(self,n):
        memory,delay,owner,level,_,_=super().initial(n)
        short,mem=self.filter.initial(n)
        return memory,delay,owner,level,mem.flatten(1),short


class Recorder:
    """One-way capture of measured contributions after each native contact."""
    def __init__(self,model,arm):
        self.count=1 if arm=="select"else 2
        self.raw=model.goal.contacts.weight.new_zeros(B,2*D+self.count*3)

    def __call__(self,mod,inputs,output):
        x=inputs[0][:,0]
        z,_,g,r=output
        if self.count==1:
            g,r=g.unsqueeze(-1),r.unsqueeze(-1)
            d=torch.ones_like(g)
        else:r,d=r
        self.raw.copy_(torch.cat((x,z[:,0],g[:,0],r[:,0],d[:,0]),1))


class Observer(Pulse):
    def __init__(self,model,depth,arm):
        self.depth=depth
        self.current=torch.zeros(B,1,640,device="cuda")
        self.v=torch.zeros(B,640,device="cuda")
        self.sensor=Recorder(model,arm)
        self.enabled=False
        self.track=None
        hook=model.goal.filter.register_forward_hook(self.sensor)
        try:Clock.__init__(self,model,"cuda")
        finally:hook.remove()
        assert self.buf.shape==(B,WIDTH if arm=="select"else NEW)

    def advance(self,lists,state=None):
        if not self.enabled:return super().advance(lists,state)
        # Same left padding as Clock.advance. Copy into an examiner tape only.
        assert state is not None and len(lists)==B and self.track is None
        n=max(map(len,lists))
        assert 2<=n<=160
        x=torch.tensor([[0]*(n-len(p))+p for p in lists],device=self.x.device)
        assert x.min()>=0 and x.max()<4096
        self.buf.copy_(state)
        tape=self.sensor.raw.new_empty(n,*self.sensor.raw.shape)
        for step,t in enumerate(x.unbind(1)):
            self.x[:,0].copy_(t)
            data=self.one()
            tape[step].copy_(self.sensor.raw)
            self.buf.copy_(torch.where(t[:,None]!=0,data[:,4096:],self.buf))
            self.ticks+=1
        self.track=(x.cpu(),tape.transpose(0,1).contiguous().cpu())
        return data[:,:4096].cpu().clone(),self.buf.clone()


class Authoring(Author):
    def __init__(self,net,lex,s,arm,port):
        self.net,self.lex,self.surface,self.arm=net,lex,s,port
        self.allowed=torch.tensor(lex.legal,device="cuda",dtype=torch.bool)
        assert self.allowed.shape==(4096,)and self.allowed[3]and not self.allowed[:3].any()
        self.clock=Observer(net.writer,12,arm)
        clk=self.clock
        # Test both nonzero evidence and a separate body current during capture.
        test=[tuple(x.clone() for x in g)for g in clk.init]
        test[-2][0].fill_(.5)
        test[-2][3].fill_(1.)
        test[-2][4].fill_(.5)
        test[-2][5][:,:H].copy_(torch.arange(B,device=clk.x.device)[:,None]/B)
        test=tuple(test)
        for donor in ((False,True)if arm=="donor"else(False,)):
            if arm=="donor":net.writer.goal.filter.exchange(donor)
            for value in (0.,.125):
                clk.current.fill_(value)
                clk.buf.copy_(pack(test))
                clk.x.fill_(2)
                expected=voltage(net.writer,clk.x,clk.current,12,test)
                actual=clk.one()
                assert torch.equal(actual,torch.cat((expected[0][:,0],pack(expected[1])),1))
                assert torch.equal(clk.v,expected[2][:,0])and clk.sensor.raw.isfinite().all()
        if arm=="donor":net.writer.goal.filter.exchange(False)
        clk.current.zero_()
        clk.buf.copy_(pack(clk.init))
        clk.x.fill_(1)
