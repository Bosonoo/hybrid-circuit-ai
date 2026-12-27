"""FARECHECK. Matched intervention on the trace and the rest of the state."""
import sys,shutil,time
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import anchorline_run as parent
import test_farecheck_public as s
from anchorline_run import g,c,r,torch


def site(h,i,f):
    assert i in (1,2,3) and f in s.FAMILIES
    return h/f"v2farecheck{i}"/f


def prepare(h,i,f):
    net,opt,cfg = parent.create(h,i,f,"feedback")
    d = parent.site(h,i,f,"feedback")
    earlier = g.read(d/"repeat.json")
    assert earlier["proof"]==g.read(d/"exam.json")["proof"] and cfg==earlier["config"]
    assert r.resume(d,cfg,net,opt,s.an.STEPS)==g.read(d/"fit.json")["rows"]
    assert g.digest(net.state_dict())==earlier["proof"]["model"]
    names = (*cfg["code"],"anchorline_run","test_farecheck_public","farecheck_run")
    meta = dict(seed=i,learner=f,old=c.seal(s.routes("original")),new=c.seal(s.routes("fresh")),
                previous=g.sha(d/"repeat.json"),fixed=g.digest(net.state_dict()),
                code={n:g.sha(Path(__file__).with_name(n+".py")) for n in names})
    assert all(meta["code"][k]==z for k,z in cfg["code"].items())
    return net.eval().requires_grad_(False),meta,earlier["proof"]


@torch.no_grad()
def run_case(net,mode,deck,reverse):
    origin,commands = s.routes(deck)
    target = torch.tensor(origin)
    inputs = [net.emb(torch.tensor(q)+24)for q in commands]
    query = net.emb(torch.full((s.CASES,),47))
    truth = [torch.tensor(v)for v in s.truth(deck)]
    rows = []
    def leg(j,signal,state,wrong):
        _,state = net.step(signal,state)
        _,state = net.step(inputs[j-1],state)
        z,state = net.step(query,state)
        y = r.selected(z)[1]
        wrong = torch.where(wrong.eq(0)&y.ne(truth[j-1]),j,wrong)
        return net.body.response(z,mode),state,wrong,y

    def peek(branch,j,signal,state,wrong,y):
        before = g.digest((state,signal))
        logits,after = net.ask(state)
        pred = r.selected(logits)[1]
        assert g.digest((state,signal))==before
        m = state[1]
        x = g.b.norm(net.query.expand(len(m),-1))
        kept = net.hold(torch.cat((x,m),1)).sigmoid().double().mean()
        displacement = (after[1]-m).double().abs().mean()
        true = logits.gather(1,target[:,None])[:,0].double()
        rival = logits.scatter(1,target[:,None],-torch.inf).amax(1).double()
        margin = (true-rival).mean()
        rows.append(dict(branch=branch,leg=j,station=c.code(y.tolist()),answer=c.code(pred.tolist()),
            mistake=s.an.flat([s.an.ALPHABET[v]for v in wrong.tolist()]),before=before,
            after=g.digest((after,signal)),scores=g.digest(logits),hold_ppm=round(float(kept)*1e6),
            distance_ppm=round(float(displacement)*1e6),margin_ppm=round(float(margin)*1e6)))
        if j not in s.events(deck): return state
        return (after[0] if branch in ("advance","protect") else state[0],
                after[1] if branch in ("advance","trace") else state[1])

    live = net.emb(target+1),None,torch.zeros_like(target)
    for j in range(1,5):
        saved = leg(j,*live)
        live = saved[:3]
    for b in (s.MODES[::-1] if reverse else s.MODES):
        current,state,wrong,y = saved
        state = peek(b,4,*saved)
        for j in range(5,33):
            current,state,wrong,y = leg(j,current,state,wrong)
            if j in s.PROBES: state = peek(b,j,current,state,wrong,y)
    return sorted(rows,key=lambda z:(z["branch"],z["leg"]))


def run(h,i,f,phase):
    assert phase in ("exam","repeat")
    assert shutil.disk_usage(h).free>17*2**30 and not any((p/".git").exists()for p in (h,*h.parents))
    start = time.monotonic()
    loc = site(h,i,f)
    loc.mkdir(exist_ok=True,parents=True)
    net,meta,original = prepare(h,i,f)
    dest = loc/(phase+".json")
    if dest.exists():
        assert g.read(dest)["config"]==meta
        return
    reverse = phase=="repeat"
    checks = defaultdict(list)
    proof = {}
    for mode in (s.TYPES[::-1] if reverse else s.TYPES):
        reference = {(v["branch"],v["leg"]):v for v in original["tests"][mode]["answers"]}
        tag = dict(mode=mode)
        tests = {}
        for deck in (s.DECKS[::-1] if reverse else s.DECKS):
            paths = run_case(net,mode,deck,reverse)
            s.recount(checks,deck,paths,tag,reference)
            tests[deck] = paths
        proof[mode] = tests
    assert g.digest(net.state_dict())==meta["fixed"]
    if reverse:
        earlier = g.read(loc/"exam.json")
        assert earlier["config"]==meta and earlier["proof"]==proof
    seconds=time.monotonic()-start
    g.save(dest,dict(config=meta,proof=proof,seconds=seconds,checks=checks))
    print("FARECHECK",i,f,phase,round(seconds,3),
          [tuple(v.values())for v in checks["decisions"]if v["mode"]=="soft"],flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for item in sys.argv[3:]:
        i,f = item.split("/")
        run(Path(sys.argv[1]),int(i),f,sys.argv[2])
