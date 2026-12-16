"""R3HEAR. Collision of full live states and privileged probes by listener depth."""
from pathlib import Path
import sys
import torch
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from hearing_recount import (CODE,SETS,OUT,read,write,probe,total,counts,stimuli,render)
from branch_core import Branch,Room,MODELS
from canvas_exam import save
from glyph_words import digest

SAMPLES=(829513,504553)
LAYERS=("words","pooled","soma","pre","currents")


def layers(g,ids):
    arity,x=counts(g,ids)
    _,_,mask=g.fields(ids)
    bands=(mask.float() @ g.exposure(ids)).tanh().flatten(1)
    soma=g.combine(bands)
    logits=2.*g.out(soma)
    edge,sense,write,enter=g(ids)
    # The total upper and lower currents are the proposed directions.
    channels=torch.stack((sense,write,enter,edge.triu(1).sum((1,2)),edge.tril(-1).sum((1,2))),1)
    return arity,[x,bands.numpy(),soma.numpy(),logits.numpy(),channels.numpy()]


def test_line(br,frame,snap,a,b):
    prefixes=("accept","reject","ignore")
    spellings=[p+" the link from "+a+" to "+b+"." for p in prefixes]
    inputs=[render(q) for q in spellings]
    tail,ids=[torch.from_numpy(np.stack(c)).long() for c in zip(*inputs)]
    assert torch.equal(tail[0],tail[1]) and not torch.equal(ids[0],ids[1])
    g=br.net.control
    count,features=layers(g,ids)
    assert count.tolist()==[2]*3
    # A packed integer line is lossless on the contract of 10 x 12 symbols.
    literal=(ids*g.digits).sum(-1)
    effective=[]
    for k,q in enumerate(spellings):
        br.restore(snap)
        assert br.record()==snap
        br.hear(q,frame)
        rest=digest(*br.values())
        now=digest(*br.out())
        br.wait(8)
        later=digest(*br.values())
        answer=digest(*br.out())
        effective.append(dict(prefix=prefixes[k],literal=digest(literal[k]),
                  tail=digest(tail[k]),upper=float(g.exposure(ids)[k,0].norm()),
                  layers=[digest(torch.from_numpy(f[k])) for f in features],
                  state=rest,response=now,after=later,answer=answer))
    return dict(left=a,right=b,records=effective)


@torch.inference_mode()
def execute():
    torch.set_num_threads(1)
    lines,tail,ids=stimuli()
    for tag in MODELS:
        br=Branch(tag)
        n,signals=layers(br.net.control,ids)
        tests={}
        for level,z in zip(LAYERS,signals,strict=True):
            answers=probe(lines,n,z)
            tests[level]=[[row[j]["predicted"] for j in sorted(row)] for row in answers]
        visits=[]
        for seed in SAMPLES:
            room=Room(seed)
            br.clear()
            room.lesson(br)
            br.hear(room.first,room.image)
            br.wait(3)
            checkpoint=br.record()
            for a,b in (("dax","wux"),(room.names[3],room.names[0]),(room.names[4],room.names[1])):
                visits.append(test_line(br,room.image,checkpoint,a,b))
        doc=dict(tag=tag,checksum=br.identity,tests=tests,visits=visits)
        save(OUT/CODE/(tag+"_test.json"),doc)
        print(tag,len(visits),"forks",flush=True)


def grade():
    torch.set_num_threads(1)
    table=[]
    trials=[]
    lines,tail,ids=stimuli()
    for tag in MODELS:
        rec=read(OUT/CODE/(tag+"_test.json"))
        assert rec["tag"]==tag and len(rec["visits"])==6 and set(rec["tests"])==set(LAYERS)
        mark=dict(model=tag[0],seed=int(tag[-1]))
        for k,level in enumerate(LAYERS):
            result=rec["tests"][level]
            for j,style in enumerate(SETS):
                truth=[role for i,role,fmt in lines if i==j]
                assert len(result[j])==len(truth)==38
                score=sum(g==p for g,p in zip(truth,result[j],strict=True))
                table.append(dict(**mark,style=style,layer=level,correct=score,total=38))
        for j,v in enumerate(rec["visits"]):
            a,b,c=v["records"]
            assert [x["prefix"] for x in (a,b,c)]==["accept","reject","ignore"]
            for compare,p in (("reject",b),("ignore",c)):
                same={key:int(a[key]==p[key]) for key in ("tail","literal","state","response","after","answer")}
                same.update({name:int(a["layers"][k]==p["layers"][k]) for k,name in enumerate(LAYERS)})
                trials.append(dict(**mark,index=j,style=compare,base=a["upper"],other=p["upper"],**same))
        print(tag,[r["correct"] for r in table[-20:] if r["style"]=="distinct"])
    write(OUT/CODE/"per_panel.csv",table)
    write(OUT/CODE/"collisions.csv",trials)


if __name__=="__main__":
    if "--run" in sys.argv:
        execute()
    grade()
