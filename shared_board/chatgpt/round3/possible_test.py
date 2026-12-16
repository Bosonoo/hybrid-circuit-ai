"""R3W. Test actual serial interface, shuffled cards and saved predictions."""
from pathlib import Path
import hashlib
import json
import random
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from possible import Display, Thought, speak
from gesture_train import OUT, save

N = 32
SALTS = (419629,720569)
MARKS = dict(actual=90,possible=90,changed=90,reverse=90,draw=90,complete=80)


def session(r, reference):
    display = Display(r.randrange(100_000_000))
    names = r.sample(display.options,3)
    live = Thought(reference.tag, reference.network)
    other = None
    goals = display.hand[:]
    answers = {k:[] for k in MARKS}
    proof = hashlib.blake2b(digest_size=16)

    def ask(op, i, j=0, frame=None):
        if frame is None:
            display.shuffle()
            frame=display.layout()
        args=op, frame, names[i], names[j]
        text, outputs=speak(live,*args)
        proof.update(text.encode())
        proof.update(frame.numpy().tobytes() if op!="draw" else b"blank")
        if other is not None:
            assert (text,outputs)==speak(other,*args)
            assert live.record()==other.record()
        return outputs

    # The true assignments change only inside this examiner, after each
    # completed interaction. Display knows only which images are visible.
    for i in r.sample(range(3),3):
        display.shuffle()
        ask("teach",i,frame=display.layout(display.hand.index(goals[i])))
    for _ in range(7):
        i,j=r.sample(range(3),2)
        ask("commit",i,j)
        goals[i],goals[j]=goals[j],goals[i]
    a,b=r.sample(range(3),2)
    proposed=goals[:]
    proposed[a],proposed[b]=goals[b],goals[a]
    ask("imagine",a,b)
    ask("keep",*r.sample(range(3),2))
    packet=live.record()
    other=Thought(live.tag,live.network)
    other.restore(packet)
    assert other.record()==packet
    for i in r.sample(range(3),3):
        display.shuffle()
        frame=display.layout()
        for mode in r.sample(["find","possible"],2):
            result=ask(mode,i,frame=frame)
            target=goals if mode=="find" else proposed
            answers["actual" if mode=="find" else mode].append(result[0]==display.hand.index(target[i]))
    ask("commit",a,b)
    goals=proposed
    for i in r.sample(range(3),3):
        answers["changed"].append(ask("find",i)[0]==display.hand.index(goals[i]))
        display.shuffle()
        card=display.layout(display.hand.index(goals[i]))
        answers["reverse"].append(ask("reverse",i,frame=card)[1]==names[i])
        answers["draw"].append(ask("draw",i)[2]==tuple(display.world.motifs[goals[i]].tolist()))
    answers["complete"]=[all(all(x) for x in answers.values())]
    return answers, proof.hexdigest()


def percentages(samples):
    result={}
    for k in MARKS:
        outcomes=[x for item in samples for x in item[k]]
        assert len(outcomes)==N*(1 if k=="complete" else 3)
        assert all(type(x) is bool for x in outcomes)
        result[k]=round(100*sum(outcomes)/len(outcomes),5)
    return result


def check(net):
    good=net.record()
    assert net.size()==len(good)
    for bad in [good[:-1],b"",good+b"x",good[:-4]+bytes(x^1 for x in good[-4:])]:
        try:
            net.restore(bad)
        except ValueError:
            assert net.record()==good
        else:
            raise AssertionError("damaged state accepted")


def report():
    import csv
    table, compared=[],{}
    for s in "123":
        for f in "CG":
            tag=f+"PE"+s
            entry=json.loads((OUT/"R3W"/(tag+".json")).read_text())
            assert entry["tag"]==tag and [p["salt"] for p in entry["panels"]]==list(SALTS)
            for block in entry["panels"]:
                k=block["salt"]
                scores=percentages(block["bits"])
                assert block["parity"] and scores==block["percent"]
                assert compared.setdefault(k,block["history"])==block["history"]
                assert len(set(block["history"]))==N
                ok=all(scores[j]>=m for j,m in MARKS.items())
                assert ok==block["passed"]
                table.append(dict(model=f,seed=int(s),salt=k,**scores,passed=int(ok)))
    with (OUT/"R3W"/"per_panel.csv").open("w",encoding="utf-8",newline="") as out:
        export=csv.DictWriter(out,fieldnames=table[0],lineterminator="\n")
        export.writeheader()
        export.writerows(table)
    print("passed",sum(t["passed"] for t in table),"of",len(table))


@torch.inference_mode()
def test():
    torch.set_num_threads(1)
    for s in "123":
        for f in "CG":
            tag=f+"PE"+s
            net=Thought(tag)
            check(net)
            entry=dict(tag=tag,identity=net.identity,bytes=net.size(),panels=[])
            for salt in SALTS:
                r=random.Random(salt)
                cases,proof=zip(*(session(r,net) for _ in range(N)))
                percent=percentages(cases)
                passed=all(percent[k]>=m for k,m in MARKS.items())
                entry["panels"].append(dict(salt=salt,history=proof,parity=True,restored=N,
                                            percent=percent,passed=passed,bits=cases))
            save(OUT/"R3W"/(tag+".json"),entry)
            print(tag,net.size(),flush=True)
    report()


if __name__=="__main__":
    if sys.argv[1:]==["--report"]:
        report()
    else:
        test()
