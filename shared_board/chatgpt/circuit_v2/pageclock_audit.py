"""Measure actual reply and timing charges through digital and visual contacts."""
from pathlib import Path
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from slate_audit import DATA,Edition,digest,CODE,ANSWER,torch,count,make,assign,transplant,check_record,report


def labels(tokens):
    """Independent scalar count for intact intervals with a preceding reply edge."""
    positions=[]
    for row in tokens.tolist():
        active=page=False
        text=0
        sequence=[]
        for code in row:
            if code<4:
                active=code==2
                page=False
                text=0
            elif active and code==7:
                page=not page
            if active and not page and code>=8:
                text+=1
            sequence.append((active,text,active and code in (4,5,6,7),active and page and code>=8))
        positions.append(sequence)
    return torch.tensor(positions,dtype=torch.long)


def stats(net,codes,voltage):
    ages=labels(codes)
    present,number,control,light=ages.unbind(-1)
    st=net.initial(len(codes))[-2]
    plans=[]
    clocks=[]
    differences=[]
    for j in range(codes.size(1)):
        out,st=net.response(codes[:,j:j+1],voltage[:,j:j+1],st)
        plans.append(st[0].norm(dim=1))
        clocks.append(st[1])
        differences.append(out)
    plans=torch.stack(plans,1)
    clocks=torch.stack(clocks,1)
    expected=1.-net.retention[None,None,:]**number[:,:,None]
    gap=(clocks-expected).abs().amax(-1)
    missing=(plans==0.)&present.bool()
    alpha,final=net.response(codes,voltage,net.initial(len(codes))[-2])
    serial=torch.cat(differences,1)
    assert torch.equal(alpha,serial) and check_record(st,final)==0
    return dict(codes=codes.numel(),active=int(present.sum()),controls=int(control.sum()),
                observed=int(light.sum()),missing=int(missing.sum()),
                first_lost=int((control.bool()&missing&(torch.roll(plans,1,1)>0)&
                               (torch.arange(codes.size(1))>0)).sum()),
                charged_by_light=int((light.bool()&(gap>1.e-5)).sum()),
                age_mismatch=int((gap>1.e-5).sum()),max_gap=round(float(gap.max()),9))


@torch.inference_mode()
def audit(seed):
    d=report.DATA/"v2books"/"edition1"
    e=Edition(d,"cpu",seed,(3,2,3),pad=True,bookmark=True,scrap=True,dispatch=True)
    assert e.mark==DATA and e.shares==(5,3,8)
    pair,_=e.brief_batch(0,256)
    x=pair[:,:-1]
    codes=(x&CODE).long()
    assert codes.numel()==4096
    source,=report.DATA.glob("v2workspace*/prosebase"+str(seed)+".f32")
    parent=json.loads(source.with_suffix(".json").read_bytes())["progress"][-1]
    assert digest(source)==parent["sha256"] and parent["through"]==32000
    base=make("rail",fast=False)
    assign(source,base)
    original,state=base(codes)
    for k in ("slate","quartz"):
        torch.manual_seed(103+seed)
        net=make(k,fast=False)
        transplant(net,base)
        logits,st=net.practice(x,None)
        y,masked=net.practice(x^ANSWER,None)
        assert torch.equal(logits,original) and check_record(st[:base.depth],state)==0
        assert check_record(masked,st)==0 and torch.equal(y,logits)
        acc=[]
        def catch(tokens,v,old):
            acc.append(v)
            return previous(tokens,v,old)
        previous=net.response
        net.response=catch
        net.practice(x,None)
        net.response=previous
        voltage,=acc
        row=stats(net,codes,voltage)
        if k=="quartz":
            assert row["missing"]==row["age_mismatch"]==0
        yield dict(seed=seed,kind=k,parameters=count(net),
                 state=sum(t.numel() for p in net.initial(1) for t in p),
                 parent=parent["sha256"],split=e.mark,**row)


if __name__=="__main__":
    torch.set_num_threads(1)
    rows=[]
    for i in (1,2,3):
        for v in audit(i):
            print(i,v["kind"],v["first_lost"],v["missing"],v["charged_by_light"],v["age_mismatch"],v["max_gap"],flush=True)
            rows.append(v)
    report.output("pageclock_audit.csv",rows)
