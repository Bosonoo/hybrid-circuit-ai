"""TOWPATH. Cross wording on the frozen model. Labels are examiner-only."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import towline_cases as c
import incharacter_cases as deck

ARMS=("common","question","description","both","opening","possession","status")


def inputs(arm):
    assert arm in ARMS
    result=[]
    for j in range(24):
        for s,o in c.DIRECTIONS:
            old,new=[deck.trial(f,j,s,o)for f in c.FORMS]
            assert all(old[k]==new[k]for k in c.TASKS)
            a,b=[x["setup"].split(". ")for x in (old,new)]
            talk=new if arm in ("both","question")else old
            evidence={
                "common":a,"question":a,"description":b,"both":b,
                "opening":b[:-4]+a[-4:],
                "possession":a[:-4]+b[-4:-2]+a[-2:],
                "status":a[:-2]+b[-2:]
            }[arm]
            for word,line in zip(c.TASKS,talk["ask"][1:],strict=True):
                result.append((". ".join(evidence)+" "+line,old[word]))
    return result


def issued():
    return c.signature({arm:inputs(arm)for arm in ARMS})


def literal(vocab):
    types={}
    for bank,idx in ((deck.JOBS,0),(deck.DEVICES,0),(deck.DEVICES,1)):
        codes={vocab.index(u[idx])for u in bank}
        assert not set(types)&codes
        val=1+len(types)//len(bank)
        types.update({n:val for n in codes})
    return types


def phase(h,i,restart):
    import torch
    import towline_run as old
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    p=h/("v2towline"+str(i))
    q=h/("v2towpath"+str(i))
    q.mkdir(exist_ok=True)
    meta,arrays=c.data(i)
    assert old.config(i,meta)==old.read(p/"settings.json")
    assert old.read(p/"restart.json")["result"]==old.digest(p/"result.json")
    keys={k:j for j,k in enumerate(meta["vocab"])}
    sheets={label:torch.from_numpy(c.encode([x[0]for x in inputs(label)],keys))for label in ARMS}
    # Isolated novel panels have one fewer sentence. Restore original empty beat.
    sheets={k:torch.nn.functional.pad(v,(0,0,0,8-v.shape[1]))for k,v in sheets.items()}
    assert np.array_equal(sheets["common"].numpy(),arrays[3][:288])
    assert np.array_equal(sheets["both"].numpy(),arrays[3][576:864])
    link=old.save(q/"settings.json",dict(seed=i,cases=issued(),parent=old.digest(p/"result.json"),
               code=old.digest(Path(__file__)),source=old.digest(p/"settings.json")))
    records={}
    with torch.no_grad():
        for a in c.ARMS:
            source=p/(a+".npz")
            start=old.read(p/(a+".json"))
            assert old.digest(source)==start["packet"] and old.digest(p/(a+".json"))==old.read(p/"result.json")[a]
            net=old.make(i,a,len(keys))
            with np.load(source,allow_pickle=False)as arrays:
                net.load_state_dict({k:torch.from_numpy(arrays[k])for k in arrays.files},strict=True)
            assert old.stamp(net.eval())==start["model"]
            saved=start["answers"]["ordinary"]["ids"]
            answers={}
            for tag,messages in sheets.items():
                acc=[]
                for x in messages.split(72,0):
                    st=net.initial(len(x))
                    for beat in x.unbind(1):st=net.advance(st,beat)
                    raw=net.read(st)
                    assert torch.equal(raw,net(x)) and torch.isfinite(raw).all()
                    acc.extend(raw.argmax(1).tolist())
                if tag in ("common","both"):
                    j=0 if tag=="common" else 576
                    assert acc==saved[j:j+288]
                answers[tag]=acc
            records[a]=dict(answers=answers,source=old.digest(p/(a+".json")))
    mark=old.save(q/"result.json",dict(settings=link,rows=records))
    if restart:old.save(q/"restart.json",dict(seal=mark))
    print(i,restart,mark)


if __name__=="__main__":
    import os
    assert sys.flags.isolated and not sys.flags.optimize and sys.argv[1]in ("run","replay")
    for i in ((1,2,3) if sys.argv[1]=="run" else (3,2,1)):
        phase(Path(os.environ["CIRCUIT_V2_HOME"]).resolve(),i,sys.argv[1]=="replay")
