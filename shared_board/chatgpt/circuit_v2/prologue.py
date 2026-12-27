"""PROLOGUE. One 52M TINKER writer, frozen on its own work.
python -I -B prologue.py INPUTS TRIALS 1
Only verified numerical bytes from the original TINKER receipt.
"""
from pathlib import Path
import sys,os,subprocess,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import prologue_cases as c
import storyport_read as parent
from storyport_read import b,split
from study_yielding import Cooperative

PINS={"again":"cda990183c03f83348e3dd5a47ef8b83b2c2bd2cff0aca60e11f2474dcee641d",
      "fresh":"f250bbba3975fd3a09e415d18a4cf0deaeba267b816b0169e9bd6bcbe3ee84ac"}
ARM="varied"


def feed(rows):
    result=[]
    for v in rows["ids"]:
        y=v[:v.index(-1)]if -1 in v else v
        assert 1<=len(y)<=12 and 3 not in y[:-1]and (len(y)==12 or y[-1]==3)
        assert min(y)>=3
        assert v==y+[-1]*(len(v)-len(y))
        result.append(y)
    assert len(result)==12
    return result


def test():
    assert c.check()==PINS
    for v in ([3],[54,33,3],[57]*12):
        assert feed(dict(ids=[v+[-1]*(12-len(v))]*12))==[v]*12
    for v in ([],[4],[3,5,3],[0,3],[3,-1,23],[57]*13):
        try:feed(dict(ids=[v]*12))
        except AssertionError:continue
        raise AssertionError("invalid first reply")
    print("PROLOGUE role and tape checks",PINS,flush=True)


def details(w,reader):
    return {**reader.code(),**{f:w.digest(Path(__file__).with_name(f+".py"))for f in
           ("prologue_cases","prologue","seafold_read","storyport_read")}}


def initial(clock,mask,prompts):
    from seafold_read import answer,freeze,torch
    q,live=answer(clock,mask,prompts,None)
    _,st=clock.advance(prompts)
    assert freeze(st)==q["start"]
    _,clone=clock.advance(feed(q),st.clone())
    assert torch.equal(clone,live)and freeze(live)==q["end"]
    return q,st,live


def collect(clock,mask,draws,seen,leads,mode,z,kind,again,warm):
    from seafold_read import answer,freeze
    before,branches=seen
    if kind=="single":
        assert before is None
        state=None
        marker=None
    else:
        role=kind.split("_")[0]
        tape,st,live=leads[mode,z,role]
        assert tape["start"]==freeze(st)and tape["end"]==freeze(live)
        source=c.donor(mode,z,kind)
        issued=leads[source[0],source[1],role][0]
        if kind.endswith("_blank"):
            seq=[[3]for _ in range(12)]
            _,state=clock.advance(seq,st.clone())
        elif kind.endswith("_swap"):
            assert source!=(mode,z)
            seq=feed(issued)
            _,state=clock.advance(seq,st.clone())
        else:
            assert source==(mode,z)
            state=live.clone()
            seq=feed(tape)
        marker=dict(start=freeze(st),original=freeze(live),post=freeze(state),
                    observed=c.stamp(feed(tape)),entered=c.stamp(seq))
    sample=dict(first=None)
    for side in (("discuss","story")if again else ("story","discuss")):
        warm()
        replies=[]
        carry=None if state is None else state.clone()
        for j,q in enumerate(branches[side]):
            current=draws if side=="story"and j==0 else None
            out,carry=answer(clock,mask,q,carry,current)
            replies.append(out)
        sample[side]=replies
        assert state is None or marker["post"]==freeze(state)
    return dict(record=sample,source=marker,inputs=c.stamp(seen))


def run(src,out,i,phase):
    import tinker_read as reader
    from tinker_read import w,guard,torch,blue,s,Clock
    run_at=time.monotonic()
    assert phase in ("exam","repeat")
    rev=phase=="repeat"
    test()
    f,doc=parent.placement(out,i,ARM)
    original=out/f"v2tinker_eval{i}"/ARM
    prior=w.read(original/"exam.json")["proof"]
    assert prior==w.read(original/"repeat.json")["proof"]
    assert prior["ref"]["whole"]==doc["whole"]and prior["new_code"]==reader.code()
    if rev:assert (out/f"v2prologue{i}"/"exam.json").is_file()
    raw=sys.stdin.buffer.read(b.SIZE+1)
    b.verify(raw,doc["whole"])
    trial=b.mirror(out,f,raw)
    home=split(src,trial)
    folder=out/f"v2prologue{i}"
    assert folder.resolve()==folder and folder.is_relative_to(out)
    folder.mkdir(exist_ok=True,parents=True)
    file=folder/(phase+".json")
    config=dict(writer=doc["whole"],input=w.stamp(prior),seed=i,arm=ARM,pins=PINS,
                parent=w.digest(original/"exam.json"),repeat=w.digest(original/"repeat.json"),
                code=details(w,reader),noise=s.RANDOM)
    if file.exists():
        assert config==w.read(file)["proof"]["config"]
        assert w.read(file)["proof"]==w.read(folder/"exam.json")["proof"]
        return
    temperature=[]
    def warm():
        v=guard(home)
        assert v<86 and time.monotonic()-run_at<7200
        temperature.append(v)
        assert torch.cuda.max_memory_allocated()<=13*2**29
    warm()
    b.local_wire(w,f,raw)
    def order(seq):
        return list(reversed(seq))if rev else seq
    with torch.no_grad():
        net,ref=parent.source(home,i,ARM)
        assert ref==prior["ref"]
        clock=Clock(net,"cuda")
        assert clock.proof==prior["clock"]
        mask=torch.tensor(w.read(home/f"v2seafoldcourse{i}"/"queries.json")["legal"],dtype=torch.bool)
        ids=blue.b.encoder(home)
        draws=torch.from_numpy(s.c.noise())
        block=[(a,z)for a in c.CHOICES for z in (0,1)]
        storage={}
        for panel in c.PANELS:
            leads={}
            saved={}
            for mode,z in order(block):
                ctrl=c.ask(panel,mode,z,ids,"single")
                if panel=="again":
                    old=reader.cards(mode,z,ids)
                    assert old[0]==ctrl
                    ticket=prior["extended"]["samples"][mode+str(z)]
                    path=original/(mode+str(z)+"_extra.json")
                    assert ticket["raw"]==w.digest(path)and ticket["inputs"]==w.stamp(old)
                    reference=w.read(path)
                for role in order(("person","tool")):
                    header=c.ask(panel,mode,z,ids,role)[0]
                    first,st,end=initial(clock,mask,header)
                    if panel=="again":
                        k=int(role=="tool")
                        assert header==old[1][k]
                        assert first==reference["brief"][k]
                    leads[mode,z,role]=(first,st,end)
                shots=[leads[mode,z,k][0]for k in ("person","tool")]
                main=collect(clock,mask,draws,ctrl,leads,mode,z,"single",rev,warm)
                if panel=="again":
                    assert reference["long"]==main["record"]
                saved[mode+str(z)]=dict(short=shots,arms=dict(single=main))
            roles=c.ALL if panel=="again"else c.MAIN
            for mode,z in order(block):
                group=saved[mode+str(z)]
                for kind in order(roles[1:]):
                    view=c.ask(panel,mode,z,ids,kind)
                    result=collect(clock,mask,draws,view,leads,mode,z,kind,rev,warm)
                    group["arms"][kind]=result
                    assert w.flat(net)==doc["whole"]
                warm()
                print("PROLOGUE",i,phase,panel,mode,z,clock.ticks,
                      round(time.monotonic()-run_at,1),flush=True)
            p=folder/(panel+".json")
            if not p.exists():
                assert not rev
                reader.r.note(p,saved)
            assert w.read(p)==saved
            storage[panel]=dict(file=w.digest(p),tape=w.stamp(saved))
        assert w.flat(net)==ref["whole"]
        assert torch.equal(draws,torch.from_numpy(s.c.noise()))
        result=dict(config=config,ticks=clock.ticks,tapes=storage,layout=clock.proof,
                    limits=[12,s.c.CAP],vocabulary=w.stamp(mask.tolist()))
        if rev:assert result==w.read(folder/"exam.json")["proof"]
        warm()
        reader.r.note(file,dict(proof=result,seconds=time.monotonic()-run_at,
                      heat=max(temperature),peak=torch.cuda.max_memory_allocated()))
        print("PROLOGUE",i,phase,clock.ticks,w.stamp(result),flush=True)


def supervise(src,out,i):
    f,doc=parent.placement(out,i,ARM)
    if "MIDLINE_COPY"in os.environ:
        import study_twin as twin
        alt=Path(os.environ["MIDLINE_COPY"])
        twin.valid(out,alt)
        raw=twin.twin(out,alt,f)
    else:
        with Cooperative(f)as read:raw=read.read()
    b.verify(raw,doc["whole"])
    for phase in ("exam","repeat"):
        cmd=[sys.executable,"-I","-B",str(Path(__file__).resolve()),str(src),str(out),str(i),phase]
        subprocess.run(cmd,input=raw,check=True,timeout=7200)
        b.verify(raw,doc["whole"])
        assert (f,doc)==parent.placement(out,i,ARM)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if sys.argv[1:]==["check"]:
        test()
        sys.exit()
    src,out=map(Path,sys.argv[1:3])
    assert src.resolve()==src and out.resolve()==out and out==Path(os.environ["CIRCUIT_V2_HOME"])
    split(src,out)
    i=int(sys.argv[3])
    assert i in (1,2,3)
    if len(sys.argv)==4:supervise(src,out,i)
    else:
        assert len(sys.argv)==5
        run(src,out,i,sys.argv[4])
