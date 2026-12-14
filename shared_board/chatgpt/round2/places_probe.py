"""PX. Forked location questions at fixed depths of a new language game."""
import argparse
import hashlib
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import Codec,WORK,HERE,load_json,save_json
from places import Script,START,WORDS,answer,exchange
from places_test import grade,load_model
from links_test import restore
from speak import Stream
from train import setup,clock

N = 384
CUTS = (0,1,2,3,6)


def cases(seed):
    rng = np.random.default_rng([37453,seed])
    ri = lambda n:rng.integers(n,size=N)
    order = rng.random((N,3)).argsort(1)
    ix = rng.permutation(N)%6
    state = START[ix]
    r = np.arange(N)
    data = Script()
    statements,events,questions,goals = [],[],{},{}
    for k in range(3):
        who = order[:,k]
        statements.append(data.tells[ri(len(data.tells)),who,state[r,who]])
    for depth in range(7):
        if depth>0:
            g,pair = ri(2),ri(6)
            events.append(data.acts[g,ri(data.acts.shape[1]),pair])
            state = exchange(state,g,pair)
        if depth in CUTS:
            questions[depth],goals[depth] = [],[]
            for way in range(2):
                for u in range(3):
                    questions[depth].append(data.asks[way,ri(data.asks.shape[1]),u])
                    goals[depth].append(answer(state,np.full(N,way),np.full(N,u)))
            goals[depth] = np.stack(goals[depth],axis=1)
    assert np.bincount(ix).tolist()==[64]*6
    assert np.all((goals[1]!=goals[0]).sum(1)==4)
    return ix,statements,events,questions,goals


class Probe(Stream):
    def __init__(self,net,c):
        super().__init__(net,c)
        self.stats = defaultdict(list)
        self.content = [c.inp[w] for group in WORDS for w in group]
        self.hash = hashlib.blake2b(digest_size=12)

    def message(self,lines,state,kind):
        self.hash.update(lines.tobytes())
        turn = self.step(lines,state)
        out = self.generate(turn)[0]
        if hasattr(self.net,"salience"):
            # Observe the real input and learned control connections after the turn.
            # These calculations have no path back into any run of the model.
            net = self.net
            ids = self.tensor(lines)[:,0,:,0].long()
            x = net.wires(ids).tanh()
            gates = (2.*net.control(x.sum(1))).sigmoid()
            score = 6.*net.salience(x).transpose(1,2)+net.ramp
            lookup = score.masked_fill(ids[:,None].eq(0),-1.e4).argmax(-1)
            chosen = ids.gather(1,lookup)
            matched = sum(chosen.eq(t).to(torch.int32) for t in self.content).bool()
            valid = matched.all(1) & (chosen[:,0].eq(chosen[:,1])==(kind=="ask"))
            self.stats[kind].append(torch.cat((gates,valid.float()[:,None]),1).cpu().numpy())
        return out,turn.state

    def summary(self):
        parts = {}
        for kind,rows in self.stats.items():
            x = np.concatenate(rows)
            parts[kind] = dict(total=len(x),write=float(x[:,0].mean()),reflect=float(x[:,1].mean()),
                               read=float(x[:,2].mean()),high=int((x[:,1]>.5).sum()),key=int(x[:,3].sum()))
        return parts


def count_hits(y,sel):
    return [int(y[sel].sum()),int(y[sel].size)]


@torch.inference_mode()
def run(prefix,name,c,device):
    net,meta = (load_model if prefix=="P1" else restore)(name,c,device,prefix)
    stream = Probe(net,c)
    ix,info,events,questions,target = cases(int(name[1]))
    row = dict(name=name,started=clock(),prefix=prefix,practice=meta["practice"],depths={})
    st = None
    for lines in info:
        _,st = stream.message(lines,st,"tell")
    for depth in range(7):
        if depth>0:
            _,st = stream.message(events[depth-1],st,"act")
        if depth not in CUTS:
            continue
        y = target[depth]
        d = dict(answers=y,direction=np.zeros_like(y))
        d["direction"][:,3:] = 1
        answers = []
        for k,prompts in enumerate(questions[depth]):
            # Always branch from st. Never use the new state of a question.
            out,_ = stream.message(prompts,st,"ask")
            answers.append(grade(out,d,k)[2])
        prediction = np.stack(answers,1)
        hit = prediction==y
        report = dict(right=int(hit.sum()),n=hit.size,all6=int(hit.all(1).sum()),
                      familiar=count_hits(hit,ix<5),held=count_hits(hit,ix==5))
        if depth==1:
            different = y!=target[0]
            report.update(affected=count_hits(hit,different),unchanged=count_hits(hit,~different),
                          stale=count_hits(prediction==target[0],different))
        row["depths"][str(depth)] = report
    row.update(ended=clock(),data=stream.hash.hexdigest(),gates=stream.summary())
    save_json(WORK/f"PX_{prefix}_{name}_result.json",row)
    print(clock(),prefix,name,"done",flush=True)


def render(export):
    folder = HERE/"results"/"PX"
    lines = ["PX | Six separate questions from the same running history. Last reply counts.",
             "Group  before, familiar /1920 held /384    changed, stale /1536     unchanged /768   right at 0 1 2 3 6 /2304   all6 at 0 /384"]
    keys = {}
    decisions = {}
    for prefix in ("P1","P1R"):
        for a in "CG":
            for s in "123":
                name = a+s
                f = f"PX_{prefix}_{name}_result.json"
                if export:
                    save_json(folder/f,load_json(WORK/f))
                r = load_json(folder/f)
                before = load_json(folder.parent/prefix/f"{prefix}_{name}_game_result.json")
                assert r["name"]==name and r["practice"]==before["meta"]["practice"]
                assert keys.setdefault(s,r["data"])==r["data"]
                b = r["depths"]
                first,x = b["0"],b["1"]
                assert first["held"][1]==384 and x["affected"][1]==1536 and x["unchanged"][1]==768
                assert all(b[str(i)]["n"]==2304 for i in CUTS)
                lines.append(f"{prefix:3s} {name}        {first['familiar'][0]:4d}           {first['held'][0]:4d}          "
                             f"{x['affected'][0]:4d}  {x['stale'][0]:4d}              {x['unchanged'][0]:4d}      "
                             +" ".join(f"{b[str(i)]['right']:4d}" for i in CUTS)+f"      {first['all6']:3d}")
                ok = dict(D=first["held"][0]>=.9*384,A=x["affected"][0]>=.80*1536)
                if prefix=="P1R":
                    v = r["gates"]
                    assert v["act"]["total"]==6*N and v["ask"]["total"]==30*N
                    ok.update(R=all((z["high"]>=.9*z["total"] if k=="act" else z["high"]<=.1*z["total"])
                                    for k,z in v.items()),K=all(z["key"]>=.9*z["total"] for z in v.values()))
                decisions[prefix,name] = ok
    lines.append("\nP1R medians not used. Per-message means, percent with reflection above half and with both word choices correct.")
    lines.append("Run  kind  write   reflect   read   high %   words %")
    for a in "CG":
        for s in "123":
            name = a+s
            row = load_json(folder/f"PX_P1R_{name}_result.json")
            for k in ("tell","act","ask"):
                z = row["gates"][k]
                lines.append(f"{name}   {k:4s}  {z['write']:.4f}  {z['reflect']:.4f}  {z['read']:.4f}  "
                             f"{100*z['high']/z['total']:6.2f}  {100*z['key']/z['total']:6.2f}")
    for prefix in ("P1","P1R"):
        for a in "CG":
            for k in decisions[prefix,a+"1"]:
                v = [decisions[prefix,a+s][k] for s in "123"]
                pred = prefix=="P1R" and k=="D"
                lines.append(f"{prefix:3s} {a} {k} {''.join('P' if b else 'F' for b in v)} "
                             f"{'PASS' if all(v) else 'FAIL'} {'RIGHT' if all(v)==pred else 'WRONG'}")
    text = "\n".join(lines)+"\n"
    if export:
        (folder/"digest.txt").write_text(text,encoding="utf-8",newline="\n")
    else:
        assert (folder/"digest.txt").read_text(encoding="utf-8")==text
    print(text)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="*")
    ap.add_argument("--device",default="cpu")
    ap.add_argument("--export",action="store_true")
    args = ap.parse_args()
    if not args.names:
        render(args.export)
    else:
        setup(args.device)
        c = Codec(load_json(WORK/"practice.json"))
        for name in args.names:
            for prefix in ("P1","P1R"):
                run(prefix,name,c,args.device)
