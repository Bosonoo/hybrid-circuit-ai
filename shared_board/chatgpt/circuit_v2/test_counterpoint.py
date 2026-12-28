"""COUNTERPOINT. Reversals, on-device sampling interface and state carry."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import counterpoint_run as p


def test_assignment():
    p.audit()
    assert p.pin(p.deck())==p.DECK
    for r in p.deck():
        account,prompt,people,next_line=r[6:]
        (tool,who,where),(other,their,site)=people
        assert all(x in account for x in (tool,who,where,other,their,site))
        assert tool in prompt and r[2]in prompt and other in next_line
        if r[1]=="new":
            assert tool+" is working" in prompt and other+" is broken" in prompt
            assert r[3]in(0,1)and r[4]==r[5]
        assert len({tool,who,where,other,their,site})==6


def test_noise():
    z=p.perturb(1,0,0,5,"cpu")
    assert p.torch.equal(z,p.perturb(1,0,0,5,"cpu"))and tuple(z.shape)==(5,12,4096)
    assert all(not p.torch.equal(z,p.perturb(*k,5,"cpu"))for k in ((2,0,0),(1,1,0),(1,0,1)))
    assert abs(float(z.mean())-.57722)<.015 and 1.25<z.std()<1.32
    seq=[[i+8,3,-1]for i in range(12)]
    seq[0]=[19]*70
    a=p.prefix({"tape":{"ids":seq}},"cpu")
    assert a.shape==(12,64)and a[0].tolist()==[19]*64 and a[1].tolist()==[9,3]+[-1]*62
    assert (a.ge(8)[:,12:]).sum()==52


def test_select():
    samples=[]
    states=[]
    which=[x%4 for x in range(12)]
    for j in range(4):
        ids=[([28]*j+[3]+[-1]*(3-j))for i in range(12)]
        prob=[([-0.22 if i%4==j else -0.24]*(j+1)+[0.]*(3-j))for i in range(12)]
        samples.append(dict(output=dict(tape=dict(ids=ids)),detail=dict(logp=prob)))
        states.append(tuple(j*1000+p.torch.arange(12).reshape(12,*([1]*n))for n in (1,2,3)))
    assert p.select(samples)==which and p.select([samples[0]]*4)==[0]*12
    picked=p.pick(states,which)
    for k in range(12):
        assert all(x[k].item()==k+1000*which[k]for x in picked)
    picked[0].zero_()
    assert states[1][0][1].item()==1001


if __name__=="__main__":
    p.torch.set_num_threads(1)
    test_assignment()
    test_noise()
    test_select()
    assert p.LIMIT==128
    print("COUNTERPOINT controls OK",p.pin(p.code()))

def test_coverage():
    import counterpoint_counts as score
    batch=[]
    for j,x in enumerate(p.deck()):
        alt=[dict(seed=2,arm="warm",panel=x[1],goal=x[3],tool=x[4],j=j,scene=x[0],
                 case=p.pin(x),draw=a,pieces=1,selected=int(a==2),quiet=1,ended=1,mean_log_e6=-abs(2-a),
                 story=str(a),ready=1,blocked=0,base_bad=0,open_bad=0,next_bad=0,later=int(a==2),
                 view="absent",card=0,facts=0,practice=0,every=0)for a in range(4)]
        if x[1]=="new":
            for k in (2,3):
                alt[k].update(card=k,view=str(k),facts=1,pieces=6,quiet=0)
        marked=[dict.fromkeys(score.BITS,1)for a in range(3)]
        for v,m in zip(marked,("unused","signal","light"),strict=True):v["mechanism"]=m
        q=score.aggregate([score.judged(v,marked)for v in alt])
        assert q["whole"]==int(x[1]!="known")and q["two"]==int(x[1]=="new")
        assert q["rescued"]==int(x[1]=="new")
        if x[1]=="new":batch.append(q)
    tests=score.pairsets(batch)
    assert tests["goal_whole"]==tests["tool_whole"]==8 and tests["tool_first"]==0
    batch[0]["whole"]=0
    tests=score.pairsets(batch)
    assert tests["goal_whole"]==tests["tool_whole"]==7


if __name__=="__main__":
    test_coverage()
    print("COUNTERPOINT synthetic grades OK")
