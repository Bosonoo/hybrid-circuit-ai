"""UNDERPRINT. Follow the early word in a CARBON replay in the original native transition, no training."""
from pathlib import Path
from hashlib import sha256
import argparse
import json
import sys
import time

import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from underprint_cases import (PARENT,TAG,ARM,SEED,PHASE,J,BRANCHES,SPLIT,symbol,prepare,summary,
                       scenes,REPLIES,LIMIT,assessment,STUDY,CONDITIONS,INTERVALS,BACKGROUNDS)
from carbon_run import replicate,original_choice
from longview_run import (plan as original,prepared,decode_batch,noises,QUESTIONS,turn,
                          state_distance,replay,fingerprint,digest,store,TEMP)
from spindle_cases import CAP


def design(cfg,doc,rows,inputs,earlier):
    assert doc["config"]==cfg and doc["rows"]==assessment("untouched",rows)
    keys=("carbon_cases","carbon_run","underprint_cases","underprint_run")
    assert symbol(inputs)=="206ec53649ff956a6a2c75d21096fb412996aa0a5cb826e66ba1b16ad4ff8b1c"
    return dict(arm=ARM,seed=SEED,phase=PHASE,example=J,parent=cfg,inputs=symbol(inputs),
                generated=doc["sha256"],policy={k:digest(Path(__file__).with_name(k+".py")) for k in keys},
                previous=symbol(earlier),step=SPLIT,cap=CAP,length=LIMIT,branches=list(BRANCHES))


def distance(state,phase):
    result=[]
    for n,(key,(bg,choice)) in enumerate(zip(BRANCHES,CONDITIONS,strict=True)):
        ref=BACKGROUNDS.index(bg)
        layer=[]
        for block in state:
            diff=torch.cat([(x[n].double()-x[ref].double()).abs().reshape(-1) for x in block])
            assert torch.isfinite(diff).all()
            layer.append(float(diff.max()))
        result.append(dict(stage=phase,branch=key,maximum=max(layer),
                        **{"block"+str(j):v for j,v in enumerate(layer)}))
    return result


def reminder(reader,mask,s,rng):
    d=list(scenes())[J]
    records={}
    checks=[]
    u=s
    for q,txt in (("item",QUESTIONS[0]),("job",QUESTIONS[1])):
        records[q],u=turn(reader,mask,[txt]*12,rng,u)
    check=fingerprint(u)
    ends=[]
    for condition in ("change","sham"):
        records[condition+"_ack"],begin=turn(reader,mask,[d[condition]]*12,rng,u)
        records[condition+"_prop"],state=turn(reader,mask,[QUESTIONS[2]]*12,rng,begin)
        x=reader.advance([[1,*reader.tokens(QUESTIONS[3]),3,2] for _ in range(12)],state)
        checks.extend(distance(x[1],condition+"_asked"))
        records[condition+"_name"],final=decode_batch(reader,x,mask,rng,CAP,True)
        checks.extend(distance(final,condition+"_done"))
        ends.append(fingerprint(final))
        assert check==fingerprint(u)
    return {arm:{k:x[j] for k,x in records.items()} for j,arm in enumerate(BRANCHES)},ends,checks


def common_prompt(reader,mask,records,rng):
    seq=[[0,1,*reader.tokens(d["long"]),3,2] for d in scenes()]
    start=reader.advance(seq)
    class Remember:
        decode=staticmethod(reader.decode)
        def net(self,x,s):
            self.last,done=reader.net(x,s)
            return self.last,done
    witness=Remember()
    drafts,state=decode_batch(witness,start,mask,rng,SPLIT,False)
    assert original_choice(witness.last[J:J+1,0],mask,rng[SPLIT,J])==records[J]["draft"]["ids"][SPLIT]
    for x,sample in zip(drafts,records,strict=True):
        d=sample["draft"]
        assert x["ids"]==d["ids"][:SPLIT]
        assert x["reason"]==("limit" if len(d["ids"])>=SPLIT else d["reason"])
    return state


@torch.inference_mode()
def run(root):
    watch=time.monotonic()
    reader,port,info=prepared(root,ARM,SEED,PHASE)
    sub=root/PARENT
    record=sub/"settings.json"
    assert json.loads(record.read_bytes())==original(ARM,SEED,PHASE,info)
    base=json.loads((sub/"untouched.json").read_bytes())
    raw=(sub/"untouched.private").read_bytes()
    assert sha256(raw).hexdigest()==base["sha256"]
    data=json.loads(raw)
    prior=root/STUDY
    earlier=json.loads((prior/"replies.private").read_bytes())
    assert symbol(earlier)==json.loads((prior/"result.json").read_bytes())["answers"]
    suffix=prepare(reader.codec,data[J],earlier)
    cfg=design(digest(record),base,data,suffix,earlier)
    out=root/TAG
    out.mkdir(exist_ok=True)
    meta=out/"settings.json"
    if meta.exists():
        assert json.loads(meta.read_bytes())==cfg
    else:
        store(meta,cfg)
    if (out/"result.json").exists():
        raise FileExistsError("existing result")
    rng=noises(SEED)
    audit=common_prompt(reader,port.mask,data,rng)
    start=replicate(audit)
    assert fingerprint(start)==fingerprint(replay(start))
    # The first replacement choice was checked on the original prefix.
    print("prefix",SPLIT,len(suffix),round(time.monotonic()-watch),flush=True)
    tail=torch.tensor([suffix[k] for k in BRANCHES])
    assert port.mask[tail].all() and tail.shape==(12,LIMIT-SPLIT)
    state=start
    deltas=[]
    for j,piece in enumerate(tail.unbind(1)):
        outp,state=reader.net(piece[:,None],state)
        if j+1-2 in INTERVALS:
            deltas.extend(distance(state,"delay"+str(j+1-2)))
            print("subsequent",j+1-2,round(time.monotonic()-watch),flush=True)
        if j+1<tail.shape[1]:
            assert original_choice(outp[:,0],port.mask,rng[SPLIT+j+1,J])==int(tail[0,j+1])
    restored=replay(state)
    assert state_distance(state,restored)==0
    a,ends,dist=reminder(reader,port.mask,state,rng)
    b,check,check_dist=reminder(reader,port.mask,restored,rng)
    assert a==b and ends==check
    assert dist==check_dist
    table,score=summary(earlier,a)
    proof=dict(config=digest(meta),model=info["sha256"],prefix=fingerprint(audit),
               start=fingerprint(start),state=fingerprint(state),ends=ends,restart=1,
               same=LIMIT,step=SPLIT,n=len(suffix),score=score,trace=deltas+dist,answers=symbol(a),counts=table,
               seconds=time.monotonic()-watch)
    keep=out/"replies.private"
    raw=json.dumps(a,ensure_ascii=True,sort_keys=True,separators=(",",":")).encode()
    if not keep.exists():
        with keep.open("xb") as f:
            f.write(raw)
    assert keep.read_bytes()==raw
    store(out/"result.json",proof)
    print("verified",proof["same"],round(proof["seconds"],2),
          [(x["branch"],x["change"],x["discussion"],x["other_damage"]) for x in table])


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    run(cli.parse_args().root)
