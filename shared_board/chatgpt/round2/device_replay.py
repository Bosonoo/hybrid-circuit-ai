"""PVR. Preserve the original carry assertion, compare CPU with CUDA on whole histories."""
import argparse
import math
from pathlib import Path
import sys
import torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from world_exam import Codec,WORK,load_json,save_json,State,size,digest,BATCH,Q
from world_units import source_id
from world_restart import padded,speak,restart_cases,state_hash
from world_text import SAMPLE,SAMPLE_WANT,Text,pack,restore
from pulse_local_exam import OLD,TAG,prior,NAMES,STEPS,setup
from pulse_local import make

OUT = HERE/"results"/"PVR"
PAIRS = {OLD:prior,TAG:make}
DEVICES = ("cpu","cuda")


def verified(n,c,device,tag,factory,steps):
    assert n in getattr(factory,"allowed",NAMES)
    stem = tag+"_"+n
    item = torch.load(WORK/(stem+".pt"),map_location="cpu",weights_only=True)
    m = item["meta"]
    assert m==load_json(WORK/(stem+"_train.json")) and m["tag"]==tag and m["name"]==n
    assert m["updates"]==steps and len(m["log"])==steps//300
    assert digest(item["initial"])==m["model_parent"] and digest(item["model"])==m["model_hash"]
    assert m["vocabulary"]==c.hash and c.lex==item["lex"]
    net = factory(n)
    assert m["total"]==size(net) and m["state"]==sum(t.numel() for t in net.rest(1))
    net.load_state_dict(item["initial"],strict=True)
    net.load_state_dict(item["model"],strict=True)
    net.to(device).eval()
    assert digest(net.state_dict())==m["model_hash"]
    last = item["last"]
    assert last.shape[::2]==(BATCH,Q) and digest(dict(last=last))[:32]==m["last"]
    assert digest(item["carry"])[:32]==m["carried"]
    return net,State(**item["carry"]),last.to(device),m


def histories(c):
    rows = restart_cases(c)
    assert len(rows)==129 and rows[0][0]+rows[0][1]==SAMPLE
    refs = [[s+"\n" for s in SAMPLE_WANT]]
    held = dict(namedNew=0,recallNew=0)
    for k in ("fresh","extended"):
        book = Text(c,k)
        for i,j in book.sessions:
            if len(refs)==len(rows):
                break
            a,b,_ = rows[len(refs)]
            if a+b==book.q[i:j]:
                refs.append(book.y[i:j])
                for key in held:
                    held[key] += int(book.masks[key][i:j].sum())
        if len(refs)==len(rows):
            break
    for (a,b,w),r in zip(rows,refs,strict=True):
        assert len(r)==len(a+b) and r[len(a):]==[s+"\n" for s in w]
    return rows,refs,held


def compare(left,right):
    out = {}
    for key,x,y in zip(("cells","links"),left,right,strict=True):
        assert x.shape==y.shape and x.dtype==y.dtype==torch.float32
        assert x.isfinite().all() and y.isfinite().all()
        off = ~torch.isclose(x,y,atol=.0015,rtol=.004)
        try:
            torch.testing.assert_close(x,y,atol=.0015,rtol=.004)
        except AssertionError:
            assert off.any()
        else:
            assert not off.any()
        error = (x-y).abs().flatten(1)
        high = error.amax(1) if error.numel() else torch.zeros(len(x))
        out[key] = dict(width=error.shape[1],errors=off.flatten(1).sum(1).tolist(),
                        peak=high.tolist(),observed=digest({key:x}),expected=digest({key:y}))
    return out


@torch.inference_mode()
def trial(n,tag,c,x,source,receipt):
    states = []
    record = dict(name=n,tag=tag,model=receipt["model_hash"],inputs=source,
                  last=receipt["last"],carry=receipt["carried"])
    for device in DEVICES:
        net,carry,last,m = verified(n,c,device,tag,PAIRS[tag],STEPS)
        assert m==receipt
        _,repeat = net(last)
        scores = compare(State(*(v.to(device) for v in carry)),repeat)
        y,h = speak(net,c,x.to(device))
        states.append(State(*(v.cpu() for v in h)))
        record[device] = dict(training=scores,answers=pack(y),fresh=state_hash(h))
    record["fresh"] = compare(*states)
    return record


def tally(r,n,width):
    assert set(r)=={"cells","links"}
    failed = set()
    result = []
    assert sum(block["width"] for block in r.values())==width
    for key in ("cells","links"):
        block = r[key]
        count,peak = block["errors"],block["peak"]
        assert len(count)==len(peak)==n
        for j,(num,high) in enumerate(zip(count,peak,strict=True)):
            assert isinstance(num,int) and 0<=num<=block["width"]
            assert math.isfinite(high) and high>=0
            if num:
                assert high>.0015
                failed.add(j)
        assert len(block["observed"])==len(block["expected"])==64
        assert (max(peak)==0)==(block["observed"]==block["expected"])
        result += [str(sum(count)),format(max(peak),".7g")]
    return " ".join([str(len(failed))]+result),not failed


def grade(export):
    c = Codec()
    rows,want,held = histories(c)
    x = padded(c,[a+b for a,b,_ in rows])
    source = source_id(repr(rows).encode())
    answers = [y for r in want for y in r]
    if export:
        OUT.mkdir(exist_ok=True)
    report = ["PVR | saved training state and new conversations on two devices",
              f"Seed order 1 2 3. Final practice batch {BATCH}. New histories {len(rows)}, replies {len(answers)}.",
              f"Among generated histories, held named draws {held['namedNew']}, held memory draws {held['recallNew']}.",
              "Practice columns (CUDA, CPU), then fresh CPU vs CUDA. Each group gives",
              "rows outside tolerance, cells outside, peak cell error, links outside, peak link error.",
              "Final columns are different histories, different replies, right CPU, right CUDA, G C H (1 passes)."]
    for tag in PAIRS:
        marks = {}
        for n in NAMES:
            receipt = load_json(HERE/"checks"/"receipts"/"fit"/f"{tag}_{n}_train.json")
            assert (receipt["name"],receipt["tag"],receipt["updates"])==(n,tag,STEPS)
            path = OUT/f"PVR_{tag}_{n}.json"
            if export:
                record = trial(n,tag,c,x,source,receipt)
                if path.exists():
                    assert record==load_json(path)
                else:
                    save_json(path,record,compact=True)
                print(tag,n,"comparison saved",flush=True)
            r = load_json(path)
            assert (r["name"],r["tag"],r["inputs"],r["model"])==(n,tag,source,receipt["model_hash"])
            assert (r["last"],r["carry"])==(receipt["last"],receipt["carried"])
            w = receipt["state"]
            a,g = tally(r["cuda"]["training"],BATCH,w)
            b,t = tally(r["cpu"]["training"],BATCH,w)
            d,u = tally(r["fresh"],len(rows),w)
            cpu,gpu = [restore(r[k]["answers"]) for k in DEVICES]
            right = [sum(p==y for p,y in zip(pred,answers,strict=True)) for pred in (cpu,gpu)]
            different = [p!=y for p,y in zip(cpu,gpu,strict=True)]
            i,bad = 0,0
            for ref in want:
                bad += int(any(different[i:i+len(ref)]))
                i += len(ref)
            assert i==len(answers)
            gates = (g,t,not bad and u)
            marks[n] = gates
            report.append(f"{tag} {n} {a} {b} {d} {bad} {sum(different)} {right[0]} {right[1]} "
                          +" ".join(str(int(q)) for q in gates))
        for arm in "CFGP":
            scores = [all(marks[arm+s][j] for s in "123") for j in range(3)]
            report.append(f"{tag} {arm} all seeds "+" ".join(k if ok else "-" for k,ok in zip("GCH",scores,strict=True)))
    path = OUT/"digest.txt"
    rendered = "\n".join(report)+"\n"
    if export:
        path.write_text(rendered,encoding="utf-8",newline="\n")
    assert path.read_text(encoding="utf-8")==rendered
    print(rendered,end="")


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export",action="store_true")
    setup()
    grade(ap.parse_args().export)
