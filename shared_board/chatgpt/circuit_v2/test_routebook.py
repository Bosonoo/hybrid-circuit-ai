"""CPU self-tests, including identical observations with changed external labels."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import routebook_read as r
from routebook_read import c,w,torch
import test_routebook_public as e


class Loop:
    """Test fixture. First output always a station, later outputs always silent."""
    def __init__(self,k):
        self.k=k
        self.x=torch.zeros((12,1),dtype=torch.long)
        self.buf=torch.zeros(12,2)
        self.ticks=0

    def p(self):
        guess=torch.where(self.buf[:,0]==0,self.k,3)
        return torch.full((12,4096),-500.).scatter_(1,guess.view(-1,1),500.)

    def one(self):
        self.buf[:,0]+=1
        self.buf[:,1]+=self.x[:,0]
        return torch.cat([self.p(),self.buf],1)

    def advance(self,rows,state=None):
        if state is None:self.buf.zero_()
        else:
            self.buf.copy_(state)
            n=max(map(len,rows))
            for line in zip(*([0]*(n-len(row))+row for row in rows),strict=True):
                self.x[:,0].copy_(torch.tensor(line))
                self.one()
        return self.p(),self.buf.clone()


def check(home):
    torch.set_num_threads(1)
    assert c.audit()==r.PIN==e.FIXED
    assert len(r.code())>=18
    tok,mask,letters,obs,targets=r.prepare(home,1)
    process=Loop(targets["200"]["true"][0][0])
    free=r.free(process,mask,obs,r.rolls(),False,lambda:None)
    probe=r.diagnosis(process,mask,obs,targets,r.rolls(),False,lambda:None)
    raw=dict(free=free,probe=probe)
    rows=r.compare(raw,tok,mask,letters)
    assert sum(v["station"]for v in rows)>0
    record=dict(runs=[dict(seed=1,arm="open")],visits=[dict(seed=1,arm="open",**v)for v in rows])
    assert all(q["worker"]==q["event"]==q["visits"]==q["unwanted"]==0 for q in e.summarize(record)["evidence"])
    assert free==r.free(process,mask,obs,r.rolls(),True,lambda:None)
    flipped={idx:dict(true=z["opposite"],opposite=z["true"])for idx,z in targets.items()}
    changed=r.diagnosis(process,mask,obs,flipped,r.rolls(),True,lambda:None)
    assert flipped!=targets
    for k,z in changed.items():
        assert z["true"]==probe[k]["opposite"] and z["opposite"]==probe[k]["true"]
    assert free==r.free(process,mask,obs,r.rolls(),False,lambda:None)
    for row in c.cases(2,0,0):
        true,false=row["worker"],row["other"]
        tail=f'The crowd {row["effect"]}.'
        for person in (true,false):
            s=f'{person} used the {row["tool"]}.'
            def exam(text):
                return r.prose(row,dict(text=text,reason="end"))
            x=exam(s+tail)
            assert x["event"]==(person==true)and x["contrary"]==(person==false)
            assert not x["form"] and not exam(tail+s)["event"]
            assert not exam(s.replace("used","never used")+tail)["event"]
            assert not exam(f"{true} and {false} used the {row['tool']}. "+tail)["event"]
    print("ROUTEBOOK CPU",len(obs),len(rows),"blind and forced branches, reverse replay and lexical controls OK")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    check(Path(sys.argv[1]))
