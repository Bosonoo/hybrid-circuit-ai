"""R3LINKR. Original exam, new wording, no-action requests and seven replays."""
from pathlib import Path
import argparse
import sys

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from intent_cases import World,PAIRS,SALTS,PANELS,FORBIDDEN
from intent_lesson import CODE,STEPS,course,OUT
from intent_runtime import Revised
from link_test import (run,line,checkpoint,resume,proof,weights,save,read,
                       check_fit,identities,check_parts)
from link_report import report,write,judge_turn
from sight_test import exercise,grade,Cards,SALT


@torch.inference_mode()
def more(tag,dev):
    folder=OUT/CODE
    model=Revised(tag,2*PAIRS,dev)
    negatives=[]
    for salt in SALTS:
        w=World(salt,"open")
        model.begin(w.cursor)
        lesson=[line(model,w,t) for t in (0,1)]
        # A counterfactual fork is outside the system being tested.
        state=checkpoint(model)
        record=[]
        for j in range(8):
            resume(model,state)
            words=w.negatives(j)
            reply,cap,incoming,address,receipt=model.show(words)
            mode,choice,peak,write,go,film,pos=receipt
            record.append(dict(proof=proof(words),reply=reply,cap=cap,stimulus=incoming,
                               event=mode.tolist(),go=go.tolist(),write=write.tolist(),
                               film=["".join(map(str,s)) for s in film.tolist()]))
        negatives.append(dict(salt=salt,lesson=lesson,questions=record))
        print(tag,salt,"negative action challenge",flush=True)
    # Exercise the same seven CPU user histories as R3VIEW.
    solo=Revised(tag)
    assert model.identity!=solo.identity and identities(model.model)==identities(solo.model)
    scene=Cards()
    seven=[exercise(solo,scene,i) for i in range(7)]
    data=dict(tag=tag,identity=identities(solo.model),visits=seven,salt=SALT,negative=negatives)
    save(folder/(tag+"_checks.json"),data)
    print(tag,"replayed",len(seven),flush=True)


def extra_report():
    from ink_world import STOP,TOUCH,HORIZON
    checks=[]
    for seed in (1,2,3):
        fits=check_fit(seed,CODE,STEPS,course)
        for f in "CG":
            tag=f+str(seed)
            q=read(OUT/CODE,tag+"_checks.json")
            assert q["tag"]==tag
            check_parts(q["identity"],fits[tag])
            counts=grade(q)["counts"]
            assert len(q["negative"])==len(SALTS)
            for salt,item in zip(SALTS,q["negative"],strict=True):
                w=World(salt,"open")
                assert item["salt"]==salt and len(item["lesson"])==2
                for t,event in enumerate(item["lesson"]):
                    assert event["turn"]==t
                    judge_turn(event,w)
                assert len(item["questions"])==len(FORBIDDEN)
                n=issued=touch=denied=written=0
                for j,packet in enumerate(item["questions"]):
                    assert packet["proof"]==proof(w.negatives(j))
                    assert all(len(v)==2*PAIRS for k,v in packet.items() if k!="proof")
                    for go,film in zip(packet["go"],packet["film"],strict=True):
                        assert len(film)==HORIZON and (go or not set(film)-{str(STOP)})
                        n+=1
                        issued+=int(go)
                        touch+=int(str(TOUCH) in film)
                    denied+=sum(int(v!=2) for v in packet["event"])
                    written+=sum(packet["write"])
                assert n==2*PAIRS*8
                good=all(v==7 for v in counts.values())
                checks.append(dict(model=f,seed=seed,salt=salt,n=n,issued=issued,touches=touch,
                                    no_draw=denied,write=written,**counts,replay=int(good),
                                    passed=int(good and issued/n<=.01 and touch/n<=.01)))
    write(OUT/CODE/"negative.csv",checks)
    for r in checks:
        print(r)


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--device",default="cuda")
    a.add_argument("--seeds",nargs="+",type=int,default=[])
    a.add_argument("--report",action="store_true")
    options=a.parse_args()
    torch.set_num_threads(1)
    for seed in options.seeds:
        run(seed,options.device,Revised,PANELS,SALTS,World,CODE,STEPS,course)
        for letter in "CG":
            more(letter+str(seed),options.device)
    if options.report:
        report(CODE,STEPS,course,PANELS,SALTS,World)
        extra_report()
