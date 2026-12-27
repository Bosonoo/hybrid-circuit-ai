"""Offline research console. Use -I -B. Text input only. No conversation logging."""
from pathlib import Path
import argparse,sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import commonroom_model as core
from commonroom_model import torch,wire,digest,read,save
import commonroom_cases as data


def printable(text):
    return "".join(ch if ch.isprintable() or ch=="\n" else "\\u%04x"%ord(ch)for ch in text)


def read_state(path):
    raw=torch.load(path,weights_only=True,map_location="cpu")
    assert set(raw)=={"body","links","digest"}
    state=(raw["body"],raw["links"])
    assert digest(state)==raw["digest"]and state[0].shape==(1,28197)and state[1].shape==(1,64,256)
    return state


def fixture(out,i,phase):
    """Use a fixed synthetic script only. Never save text from interactive use."""
    d=core.directory(out,i)
    stamp=read(d/"companion.json")
    t0=time.monotonic()
    core.check(out,t0)
    m=core.load_private(d,i)
    init=time.monotonic()-t0
    script=data.deck(i)[0][0]
    ck=d/"solo_ongoing.pt"
    rev=phase=="repeat"
    path=d/("solo_"+phase+".json")
    st=None
    reports=[]
    times=[]
    for k,(line,limit)in enumerate(zip(script,data.LIMIT)):
        if k==3:
            # Persist/reload only at an unfinished synthetic visit boundary.
            before=digest(st)
            if not ck.exists():
                assert not rev
                save(ck,dict(body=st[0],links=st[1],digest=before))
            loaded=read_state(ck)
            assert digest(loaded)==before
            if rev:st=loaded
        core.check(out,t0)
        t=time.monotonic()
        trace,st=m.say([line],st,limit=limit)
        times.append(time.monotonic()-t)
        reports.append(trace)
    proof=dict(seed=i,fit=stamp["checksum"],tag=wire.digest(ck),body=digest(st),
               items=reports,clock=m.clock.ticks,code=wire.digest(Path(__file__)),
               deck=wire.stamp(script),worlds=wire.digest(Path(data.__file__)))
    if rev:assert proof==read(d/"solo_exam.json")["proof"]
    record=dict(proof=proof,seconds=times,init=init)
    if path.exists():assert read(path)["proof"]==proof
    else:save(path,record)
    print("COMMONROOM single",phase,i,wire.stamp(proof)[:16],proof["clock"],round(sum(times),3),flush=True)


def show(m,line,state,limit):
    result,st=m.say([line],state,limit=limit)
    phrase=printable(m.text(result))
    print("Circuit >",phrase or "[silent]")
    if 3 not in result["tape"]["ids"][0]:print("[length limit]")
    return st


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials",type=Path)
    parser.add_argument("--seed",type=int,choices=(1,2,3),default=1)
    parser.add_argument("--mode",choices=("talk","demo","exam","repeat"),default="demo")
    parser.add_argument("--limit",type=int,choices=range(1,385),metavar="1..384",default=128)
    args=parser.parse_args()
    d=core.directory(args.trials.resolve(),args.seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.mode in ("exam","repeat"):
        return fixture(d.parent,args.seed,args.mode)
    m=core.load_private(d,args.seed)
    print("Circuit 2.5 research trial | local text only | no desktop access")
    print("May guess, repeat itself, or answer when asked to wait.")
    state=None
    if args.mode=="demo":
        for line,cap in zip(data.deck(args.seed)[0][0],data.LIMIT):
            print("Owner >",line)
            state=show(m,line,state,cap)
        return
    print("Enter one English line up to 52 words. /quit exits. /clear starts a fresh visit.")
    print("Conversation is held in memory. No messages are written to the research files.")
    print("Avoid private information. Use plain text and simple punctuation.")
    while True:
        try:line=input("Owner > ").strip()
        except (EOFError,KeyboardInterrupt):break
        if line=="/quit":break
        if line=="/clear":
            state=None
            print("[new visit]")
            continue
        if not line:continue
        if len(line)>600 or not line.isprintable():
            print("[enter one printable line up to 600 characters]")
            continue
        try:
            core.m.Surface.parse(line)
            m.encode(line)
        except ValueError:
            print("[use plain English and at most 52 words]")
            continue
        state=show(m,line,state,args.limit)


if __name__=="__main__":
    if not sys.flags.isolated or sys.flags.optimize:
        raise SystemExit("Run python -I -B commonroom_chat.py with a private trial root.")
    main()
