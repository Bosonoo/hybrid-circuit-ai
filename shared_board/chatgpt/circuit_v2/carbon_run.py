"""One registered CARBON replay in the original native transition, no training."""
from pathlib import Path
from hashlib import sha256
import argparse
import json
import sys
import time

import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from carbon_cases import (PARENT,TAG,ARM,SEED,PHASE,J,BRANCHES,SPLIT,symbol,prepare,effects,
                          scenes,REPLIES,LIMIT,assessment)
from longview_run import (plan as original,prepared,decode_batch,noises,QUESTIONS,turn,
                          state_distance,replay,fingerprint,digest,store,TEMP)
from spindle_cases import CAP


def design(cfg,doc,rows,suffixes,sites):
    assert doc["config"]==cfg and doc["rows"]==assessment("untouched",rows)
    keys=("carbon_cases","carbon_run")
    return dict(arm=ARM,seed=SEED,phase=PHASE,example=J,parent=cfg,
                generated=doc["sha256"],policy={k:digest(Path(__file__).with_name(k+".py")) for k in keys},
                contacts=sites,replays={k:symbol(x) for k,x in suffixes.items()},
                step=SPLIT,cap=CAP,length=LIMIT,branches=list(BRANCHES))


def replicate(s):
    assert all(v.shape[0]==12 for b in s for v in b)
    return tuple(tuple(v.index_select(0,torch.full((12,),J)) for v in b) for b in s)


def reminder(reader,mask,s,rng):
    d=list(scenes())[J]
    records={}
    def submit(key,ask,history):
        records[key],after=turn(reader,mask,[ask]*12,rng,history)
        return after
    u=submit("item",QUESTIONS[0],s)
    v=submit("job",QUESTIONS[1],u)
    check=fingerprint(v)
    ends=[]
    for condition in ("change","sham"):
        start=submit(condition+"_ack",d[condition],v)
        step=submit(condition+"_prop",QUESTIONS[2],start)
        final=submit(condition+"_name",QUESTIONS[3],step)
        ends.append(fingerprint(final))
        assert check==fingerprint(v)
    return {arm:{k:x[j] for k,x in records.items()} for j,arm in enumerate(BRANCHES)},ends


def original_choice(z,mask,q):
    logits=z[0].float().masked_fill(~mask,-torch.inf)
    return int((((logits.double()/TEMP).softmax(-1).cumsum(-1))<=q).long().sum())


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
    suffix,sites=prepare(reader.codec,data[J])
    cfg=design(digest(record),base,data,suffix,sites)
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
    print("prefix",SPLIT,len(sites),round(time.monotonic()-watch),flush=True)
    tail=torch.tensor([suffix[k] for k in BRANCHES])
    assert port.mask[tail].all() and tail.shape==(12,LIMIT-SPLIT)
    state=start
    for j,piece in enumerate(tail.unbind(1)):
        outp,state=reader.net(piece[:,None],state)
        if j+1<tail.shape[1]:
            assert original_choice(outp[:,0],port.mask,rng[SPLIT+j+1,J])==int(tail[0,j+1])
    restored=replay(state)
    assert state_distance(state,restored)==0
    a,ends=reminder(reader,port.mask,state,rng)
    b,check=reminder(reader,port.mask,restored,rng)
    assert a==b and ends==check
    table=effects(data[J],a)
    proof=dict(config=digest(meta),model=info["sha256"],prefix=fingerprint(audit),
               start=fingerprint(start),state=fingerprint(state),ends=ends,restart=1,
               same=LIMIT,step=SPLIT,n=len(sites),answers=symbol(a),counts=table,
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
