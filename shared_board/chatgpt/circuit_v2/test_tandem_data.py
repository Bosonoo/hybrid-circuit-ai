"""TANDEM. Audit both matched schooling streams before allocating the GPU."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import tandem_train as t
from tandem_train import torch,pin,sites,school,STEPS,COURSES


def audit(home,i):
    for p in (home/"v2books"/"edition1"/"alphabet.json",home/f"v2seafoldcourse{i}"/"queries.json"):
        assert home==home.resolve()and p.resolve()==p
    assert school.trial.check(i)==school.FRESH
    lex=sites.Lexicon(home,i)
    legal=torch.tensor(lex.legal,dtype=torch.bool)
    assert legal.size()==(4096,)and legal[:8].nonzero().flatten().tolist()==[3]
    orders={}
    for c in COURSES:
        events=[]
        for j in range(1,STEPS+1):
            x,y,rec=t.sample(lex,i,c,j,"cpu")
            assert x.shape==y.shape and x.size(0)==8
            assert legal[y[y>=0]].all()
            assert rec["live"]==int((x!=0).sum())+8
            assert (y[:,1:][x[:,1:]==0]==-100).all()
            events.append(rec)
        school.check_manifest(events,i,c)
        orders[c]=events
        print("TANDEM",i,c,school.proof(i,c),flush=True)
    a,b=(orders[c]for c in COURSES)
    assert sum(u["samples"]!=v["samples"]for u,v in zip(a,b))==168
    assert [v["ticks"]for v in a]==[v["ticks"]for v in b]
    print("TANDEM examples and final targets",pin(orders),int(legal.sum()))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    for k in sys.argv[2:]:audit(Path(sys.argv[1]),int(k))
