"""THREADER. No learned actor. Verify state forks, examiner and scorer."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_batiste_contract import Silent,torch,freeze
from threader_run import branch,visit,SET,SHORTER,schedule
from threader_report import counts,marks
import threader_cell as layer


class Fixture(Silent):
    def __init__(self,h):
        super().__init__(h)
        self.rc=layer.Gate("rc")
        for u in (self.rc.command,self.rc.pointer):
            torch.nn.init.normal_(u.weight)
        self.rc.command.bias[2]=6

    def say(self,lines,previous=None,limit=SHORTER):
        assert len(lines)==12 and limit==SHORTER
        x=self.surface.lines(lines)
        if previous is None:b,p=self.net.floor.initial(12),torch.zeros(12,64)
        else:_,b,p=previous
        now,(sig,mode),(_,_,q),state,prime,aux=layer.contact(self.net.floor,self.rc,b,x,p)
        rec=dict(tape=dict(ids=[[3]]*12,bad=[0]*12),attempt=[[3]]*12,routes=[[0]]*12,
            subject=freeze(state),lexical=[[-1]*15]*12,rowquery=list(map(freeze,q)),
            rowsubject=list(map(freeze,state)))
        return rec,(mode,now,state)


@torch.no_grad()
def verify(home):
    torch.manual_seed(55707)
    torch.set_num_threads(1)
    x=tuple(torch.randn(12,k)for k in (6,7,64))
    y=tuple(torch.randn(12,k)for k in (6,7,64))
    z=branch(x,y,"donor")
    assert x[0]is z[0]and x[1]is z[1]and torch.equal(z[2],y[2])and z[2]is not y[2]
    assert not branch(x,y,"zero")[2].any()
    talk=Fixture(home)
    cases=schedule(talk.lex)
    table={"runs":[],"visits":[]}
    trial=visit(talk,"rc",cases,False,lambda:None)
    assert trial==visit(talk,"rc",cases,True,lambda:None)
    for a,n in zip(SET,(0,25239,24635),strict=True):
        if a=="parent":q=visit(talk,a,cases,True,lambda:None)
        else:q=trial
        table["visits"].extend(marks(talk.lex,1,a,q,cases))
        table["runs"].append(dict(seed=1,arm=a,parameters=52605951+n,
                scripts="",deck="",base="",original="",probe="",mask=""))
    results=counts.count(table)
    assert all(not r["joint"]and not r["transfer"]and not r["signal"]for r in results["decision"])
    assert len(table["visits"])==1728
    # All timing, utterance and scoring invariants are checked even for this dummy.
    assert all(r["safe"]==1 and r["pair"]==0 for r in table["visits"])
    print("THREADER fixture only, 1728 scored records. Donor isolation, exact replay, zero success.")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    verify(Path(sys.argv[1]))
