"""Independent tests of the WATCHWORD paired exam, clock and supervision."""
from pathlib import Path
from collections import Counter
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import watchword_counts as score
from watchword_cases import a,MODES,deck,statements,orders,COUNT,batch,pin,STEPS


def fixture():
    data=[]
    for j,(pair,k,role,intro,scripts,roles)in enumerate(deck()):
        assert Counter(statements(scripts[3].lower()))==Counter(statements(scripts[4].lower()))
        for mode,line in zip(MODES,scripts,strict=True):
            no=int(mode in ("cancel","reverse"))
            address=a.position(line,roles[0])+1
            data.append(dict(j=j,pair=pair,side=k,role=role,mode=mode,intro=pin(intro),prompt=pin(line),
                  read=1,quiet=1,need=address,site=address,target=1,intent=1 if no else role,
                  action=1 if no else role,clear=no,margin=1,power=990000,hops=0,off=no,
                  keep=no,asked=1-no,words=1,right=1,approved=1))
    return data


def check():
    data=fixture()
    good,q=score.observe(data)
    assert good["pairs"]==48 and good["histories"]==good["choices"]==96
    assert good["right"]==good["said"]==288 and good["changed"]==good["wrong"]==0
    data[2].update(action=2,intent=2,off=0,asked=1,right=0,approved=0)
    data[10].update(action=1,intent=1,off=1,asked=0,right=0,approved=0)
    data[24].update(keep=0,right=0,approved=0)
    data[33].update(site=0,target=0,right=0,approved=0)
    bad,trace=score.observe(data[::-1])
    assert bad["unwanted"]==bad["simple"]==bad["refused"]==bad["wrong"]==bad["changed"]==1
    assert bad["choices"]==94 and bad["reversed"]==0 and bad["pairs"]==44
    for i in (1,2,3):
        assert Counter(orders(i))==dict.fromkeys(range(COUNT),4)and len(orders(i))==STEPS
        for j in range(COUNT):
            cards=batch(i,j)
            for k in range(48,80,2):
                book,yes,task,pos=cards[k]
                prior,no,veto,hidden=cards[k+1]
                assert book==prior and task in (2,3,4,5,6)and veto==1 and hidden==-1
                assert pos>0 and statements(yes)[:pos]==statements(no)[:pos]and yes!=no
                if ((k-48)//2+j)%2:
                    assert Counter(statements(yes.lower()))==Counter(statements(no.lower()))
    print("WATCHWORD strict grouping, order, silence, false refusal, state and practice passed")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    check()
