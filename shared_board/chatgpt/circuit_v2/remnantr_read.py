"""REMNANTR. Expand one reader inside the unchanged 52M writer, rerun all BRIAR checks.
python -I -B remnantr_read.py INPUTS TRIALS exam 1/whole
Repeat with 'repeat' in a new process, reversing all subtrials.
"""
from pathlib import Path
import time,sys,gc
sys.path.insert(0,str(Path(__file__).resolve().parent))
import briar_read as r
from briar_read import w,torch,split,guard,blue,s
import remnantr_cell as expand

ARMS=("base",*expand.MODES)


def code():
    return dict(r.stamp(),**{x:w.digest(Path(__file__).with_name(x+".py"))for x in
                             ("remnantr_cell","remnantr_read","refrain_cell","book_glint")})


def without_state(x):
    # States have different dimensionalities here. Test actual visible replies.
    if isinstance(x,dict):
        if set(x)=={"ids","bad","start","end"}:return [x["ids"],x["bad"]]
        return {k:without_state(v)for k,v in x.items()}
    if isinstance(x,list):return [without_state(z)for z in x]
    return x


def folder(home,i,mode):
    assert i in (1,2,3)and mode in ARMS
    if mode=="base":return home/f"v2briar_eval{i}"/"whole"
    return home/f"v2remnantr{i}"/mode


def proof(d):
    original=w.read(d/"exam.json")["proof"]
    assert w.read(d/"repeat.json")["proof"]==original
    assert original["scripts"]==r.stamp()
    return original


def fingerprints(path,doc):
    raw=w.read(path/"old.json")
    n=doc["ref"]["n"]
    before=w.read(path/f"ordinary{n}_answers.json")
    daily={j:a["trace"]for j,a in before.items()}
    chosen=dict(old=without_state(raw["retained"]),ordinary=without_state(daily),
                routes=doc["route"]["observed"])
    for kind,item in doc["stories"].items():
        data=w.read(path/(kind+"_voices.json"))
        assert w.stamp(data)==item["contents"]
        chosen[kind]=without_state(data)
    return {k:w.stamp(v)for k,v in chosen.items()}


def compare(original,trial,base,d):
    assert original["ref"]==trial["ref"]
    for k in ("route","retained","tests","ordinary","mask","ticks"):
        assert original[k]==trial[k],k
    for name in r.g.SETS:
        for k in ("items","summary","passed","rng"):
            assert original["stories"][name][k]==trial["stories"][name][k],(name,k)
    assert fingerprints(base,original)==fingerprints(d,trial)


@torch.no_grad()
def run(home,i,arm,phase):
    assert i in (1,2,3) and arm=="whole"and phase in ("exam","repeat")
    baseline=folder(home,i,"base")
    old=proof(baseline)
    assert old["ref"]["seed"]==i and old["ref"]["split"]=="whole"
    again=phase=="repeat"
    order=tuple(reversed(expand.MODES))if again else expand.MODES
    for mode in order:
        begin=time.monotonic()
        guard(home)
        d=folder(home,i,mode)
        d.mkdir(parents=True,exist_ok=True)
        f=d/(phase+".json")
        if f.exists():
            got=w.read(f)["proof"]
            assert got["intervention"]==code()and got["ref"]==old["ref"]
            if again:assert got==proof(d)
            continue
        torch.cuda.reset_peak_memory_stats()
        net,ref=r.source(home,i,arm)
        assert ref==old["ref"]
        expand.change(net,mode)
        assert sum(p.numel()for p in net.parameters())==w.AMOUNT
        assert not any(v.requires_grad for v in net.parameters())
        start=guard(home)
        doc=r.read(home,net,ref,d,phase)
        assert doc["tests"]==old["tests"] and doc["mask"]==old["mask"]
        doc.update(mode=mode,values=expand.VALUES,intervention=code(),baseline=w.stamp(old))
        assert ref["whole"]==w.flat(net)
        if mode=="covered":compare(old,doc,baseline,d)
        if again:assert doc==w.read(d/"exam.json")["proof"]
        peak=torch.cuda.max_memory_allocated()
        sec=time.monotonic()-begin
        assert peak<=r.k.LIMIT and sec<3600
        r.note(f,dict(proof=doc,heat=[start,guard(home)],seconds=sec,peak=peak))
        print("REMNANTR",i,mode,phase,round(sec,2),doc["ordinary"]["complete"],
            [[z["summary"][field]for field in ("named","form","grounded","both","unsolicited")]
             for name,z in sorted(doc["stories"].items())],flush=True)
        del net
        gc.collect()
        torch.cuda.empty_cache()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    home=split(*map(Path,sys.argv[1:3]))
    for value in sys.argv[4:]:
        i,a=value.split("/")
        run(home,int(i),a,sys.argv[3])
