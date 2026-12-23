"""CUEBOOKR. Compare early currents on exactly the old words and draws."""
from pathlib import Path
import sys
import time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import cuebookr_fit as study
import cuebookr_cell as electrical
import cuebook_read as course
from cuebook_read import N,w,r,g


def provenance(prior):
    home=Path(__file__).resolve().parent
    return dict(parent=w.digest(prior/"training.json"),timing=w.digest(prior/"learned.f32"),
                modules={s:w.digest(home/(s+".py"))for s in
                    ("cuebookr_cell","cuebookr_fit","cuebookr_read","cuebook_gate",
                     "cuebook_memory","cuebook_read","seafold_read")})


class Sight(course.Sight):
    def at(self,ids,donors=None):
        feature,read=self.model.gather(self.x[ids],self.r[ids])
        if self.exchange and donors is not None:
            _,opposite=self.model.gather(self.x[donors],self.r[donors])
            read=torch.cat((read,opposite),1)
        return feature,read


def load(p,i,cfg,record,arm):
    if arm=="base":return None
    assert arm in study.ARMS
    group="linked"if arm=="exchange"else arm
    net=study.current(i,torch.tensor(cfg["active"])).eval().requires_grad_(False)
    learned=record["records"][group]
    assert w.flat(net)==learned["first"] and learned["size"]==cfg["parameters"]==net.count
    w.load_flat(p/(group+".f32"),net,net.count,learned["last"])
    return net


@torch.no_grad()
def read(p,net,reader,arrays,exam,i,origin,phase,device,pre,wait=lambda:None):
    assert phase in ("exam","replay")
    now=time.monotonic()
    cfg=w.read(p/"settings.json")
    record=w.read(p/"training.json")
    assert cfg["seed"]==i and cfg["author"]==w.flat(net) and cfg["reader"]==w.flat(reader)
    assert cfg["prior"]==origin and record["settings"]==w.digest(p/"settings.json")
    assert cfg["arms"]==list(study.ARMS)
    repeat=phase=="replay"
    mask=torch.tensor(exam["legal"],dtype=torch.bool)
    draws=torch.tensor(exam["noise"],dtype=torch.float64)
    assert draws.shape==(192,24)and int(mask[:8].sum())==1 and mask[3]
    clock=r.Clock(net,device)
    proof=dict(teacher=cfg["author"],learnt=w.digest(p/"training.json"),clock=clock.proof,
               width=clock.buf.size(1),deck=w.stamp(exam),results={},ticks={},device=device)
    ready=time.monotonic()
    for arm in (reversed(study.ARMS) if repeat else study.ARMS):
        extra=load(p,i,cfg,record,arm)
        actor=electrical.Joined(reader,extra)
        sight=Sight(actor,arrays,arm=="exchange")
        start=clock.ticks
        files={}
        for j,idx in enumerate(reversed(r.EXAM) if repeat else r.EXAM,1):
            wait()
            name=r.part(idx)
            output,trace=course.visit(clock,mask,exam,idx,draws,sight)
            val=dict(output=output,trace=trace)
            if arm=="base" and (pre/("learned_"+name)).is_file():
                assert val==w.read(pre/("learned_"+name))
            result=p/(arm+"_"+name)
            if result.exists()and not repeat:
                assert w.read(result)==val
            files[name]=course.keep(result,val,repeat or result.exists())
            if j in (1,9,18):
                print(arm,j,clock.ticks,round(time.monotonic()-now,2),flush=True)
        proof["results"][arm]=files
        proof["ticks"][arm]=clock.ticks-start
    for idx in r.EXAM:
        name=r.part(idx)
        group={arm:w.read(p/(arm+"_"+name)) for arm in study.ARMS}
        main=group["base"]["output"]
        if idx[0]=="retained":assert group["linked"]==group["exchange"]
        for arm in study.ARMS:
            rec=group[arm]["output"]
            if "account"in main:assert main["account"]==rec["account"]
            for tag in (("0","1","2","3")if idx[0]=="retained"else ("story","job","tool","effect","reset")):
                assert main[tag]["start"]==rec[tag]["start"]
        for field in group["linked"]["trace"]:
            values=[group[a]["trace"][field] for a in study.ARMS]
            assert len(set(t["source"]for t in values))==1
            assert len(set(t["evidence"]for t in values[:3]))==1
            if field in ("story","job","tool","effect"):
                form,d,b=idx
                x=Sight(reader,arrays,False)
                index=("story","job","tool","effect").index(field)
                _,ordinary=x.first(idx,index)
                _,other=x.first((form,d^1,b),index)
                assert g.key(torch.cat((ordinary,other),1))==values[3]["evidence"]
            else:assert values[3]["evidence"]==values[2]["evidence"]
    assert w.flat(reader)==cfg["reader"] and w.flat(net)==cfg["author"]
    if repeat:assert w.read(p/"exam.json")["proof"]==proof
    w.write(p/(phase+".json"),dict(proof=proof,ready=ready-now,wall=time.monotonic()-now))
