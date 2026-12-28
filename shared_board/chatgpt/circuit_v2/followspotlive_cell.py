"""FOLLOWSPOTLIVE. Select question contacts within the existing continuous author."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from foyer_teach import Sum,book_cell,speakers,torch
from spotlight_cell import H
from seafold_read import Clock,pack
from bookcloth_say import Talk as Author
from quarry_teach import voltage
import bobbin_cell as cell

ARMS=("uniform","select")
WIDTH=28357


class Focus(Sum):
    def __init__(self,original,reader,arm):
        assert arm in ARMS
        super().__init__(original)
        self.speed="slow"
        self.filter=reader
        self.method="both"if arm=="select"else"uniform"

    def initial(self,n):
        return (*super().initial(n),self.contacts.weight.new_zeros(n,H))

    def forward(self,contacts,tokens,state):
        memory,delay,owner,level,retained,brief=state
        active=speakers(tokens,owner)
        clear=tokens.eq(0).unsqueeze(-1)
        writes=((active>0.) & (tokens>=8)).unsqueeze(-1)
        front=self.contacts(book_cell.norm(contacts)).float()
        old=torch.cat((delay[:,None],front[:,:-1]),1).masked_fill(clear,0.)
        mixed=front+self.lag.sigmoid()*(old-front)
        candidate,rate=self.update(mixed).float().chunk(2,-1)
        rate=rate.sigmoid()*writes
        retain=(1.-rate).masked_fill(clear,0.)
        incoming=candidate.tanh()*rate
        trace=book_cell.scan(retain,incoming,memory,self.fast)
        # 1 means "owner begins", 2 means "assistant begins", 3 ends a turn.
        # Unlabelled prose streams have no request and remain at zero.
        start=tokens.eq(1).unsqueeze(-1)
        producing=(tokens.ge(8)&active.eq(0.)).unsqueeze(-1)
        carry=torch.where(producing,self.decay,1.).float().masked_fill(start|clear,0.)
        available=book_cell.scan(carry,start.float(),level,self.fast)
        read=(1.+self.attend(front).float().tanh())*trace
        read=read*available*(active==0.).unsqueeze(-1)
        out=self.send(read).float()
        extra,(short,integral),_,_=self.filter(front.tanh(),writes.squeeze(-1),
            (start|clear).squeeze(-1),(brief,retained),self.method,self.fast)
        self.tap(extra*(available>0.)*(active==0.).unsqueeze(-1))
        new=(trace[:,-1].contiguous(),front[:,-1].contiguous(),active[:,-1:].contiguous(),
             available[:,-1].contiguous(),integral,short)
        return out,new


class Pulse(Clock):
    def __init__(self,model,depth):
        self.depth=depth
        self.current=torch.zeros(12,1,640,device="cuda")
        self.v=torch.zeros(12,640,device="cuda")
        super().__init__(model,"cuda")
        assert self.buf.shape==(12,WIDTH)

    def step(self):
        start=0
        values=[]
        for group in self.layout:
            row=[]
            for n in group:
                row.append(self.buf[:,start:start+n].contiguous())
                start+=n
            values.append(tuple(row))
        assert start==self.buf.size(1)
        out,tail,v=voltage(self.net,self.x,self.current,self.depth,tuple(values))
        self.v.copy_(v[:,0])
        return torch.cat((out[:,0],pack(tail)),dim=1)


class Talk(Author):
    def __init__(self,net,lex,s,arm,depth):
        self.net=net
        self.lex=lex
        self.surface=s
        self.allowed=torch.tensor(lex.legal,device="cuda",dtype=torch.bool)
        assert self.allowed.shape==(4096,)and self.allowed[3]and not self.allowed[:3].any()
        assert arm in cell.ARMS
        self.arm=arm
        self.clock=Pulse(net.writer,depth)
        # Check the exposed voltage survives capture and updates on replay.
        self.clock.x[:,0]=1
        self.clock.buf.copy_(pack(self.clock.init))
        expected=net.writer(self.clock.x,self.clock.init)
        r=voltage(net.writer,self.clock.x,self.clock.current,depth,self.clock.init)
        z=self.clock.one()
        assert torch.equal(z,torch.cat((expected[0][:,0],pack(expected[1])),1))
        assert torch.equal(self.clock.v,r[2][:,0])

        self.clock.current.fill_(.125)
        test=voltage(net.writer,self.clock.x,self.clock.current,depth,self.clock.init)
        assert not torch.equal(test[0],r[0])
        assert torch.equal(self.clock.one(),torch.cat((test[0][:,0],pack(test[1])),1))
        assert torch.equal(self.clock.v,test[2][:,0])
        self.clock.current.zero_()
