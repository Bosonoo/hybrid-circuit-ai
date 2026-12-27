"""JACKET. State restoration and paired reporting on the two existing FRONTPORCH ends."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import jacket_counts as review
from jacket_run import snapshot,install,torch,fit,ARMS
from jacket_counts import rows,pin,PARTS,marks,contrast,buckets


def test():
    torch.manual_seed(196113)
    part=fit.nn.ModuleDict({k:fit.nn.Linear(3,5,bias=True)for k in PARTS})
    old=snapshot(part)
    pre=[v.data_ptr()for v in part.parameters()]
    with torch.no_grad():
        for v in part.parameters():v.add_(2.)
    new=snapshot(part)
    for order in (review.ALL,review.ALL[::-1]):
        for a in order:
            install(part,old,new,a)
            for k,ch in zip(PARTS,a[1:],strict=True):
                for name,v in part[k].state_dict().items():
                    assert torch.equal(v,(old,new)[int(ch)][k][name])
            assert [v.data_ptr()for v in part.parameters()]==pre
    ref=buckets(list(rows("items","frontporch")),"seed","arm")
    out=[]
    run=[]
    for i in (1,2,3):
        base,linked=[marks(ref[i,a])for a in ("original","linked")]
        for k in base:
            if k in ("excess","blocked"):continue
            r=contrast(i,"linked","original",linked[k],base[k],k)
            assert r["gain"]==sum(linked[k])-sum(base[k])
        source={x["arm"]:x for x in rows("runs","frontporch")if x["seed"]==i}
        # Counterfeit receipts confined to this arithmetic test. They cannot be exported.
        for a in ARMS:
            data=[dict(x,arm=a)for x in ref[i,"linked"if a[2]=="1"else"original"]]
            out.extend(data)
            c=dict(seed=i,arm=a,n=52631190,warm=1,new=source["linked"]["model"],old=source["original"]["model"],
                   model="unit"+a,answers=pin(data),deck=source["original"]["deck"])
            for j,k in enumerate(PARTS):
                c.update({k:k+a[j+1],k+"_n":(4653007,1,1)[j],k+"_0":k+"0",k+"_1":k+"1"})
            run.append(c)
    z=review.total(run,out)
    assert len(z["summary"])==24 and len(z["effects"])==252 and len(z["gates"])==3
    assert all(x["writer"]==x["inlet"]==0 for x in z["gates"])
    assert sum(x["gain"]for x in z["gates"])==110
    print("JACKET state selection, opposite orders, paired recount and sham crossed effects OK")


if __name__=="__main__":test()
