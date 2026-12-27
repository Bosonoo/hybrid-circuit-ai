"""ORDERNOTE. Move the same statements in each frozen FIELDKIT account.
python -I -B ordernote_read.py INPUTS TRIALS 1
For seeds 2 and 3 add 'port' after the seed. Requires a local FIELDKIT repeat.
"""
from pathlib import Path
import sys,subprocess,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import ordernote_cases as build
import fieldkit_read as source_reader
from fieldkit_read import c,p,split,cache,order
FIXED=build.PIN
INPUTS=build.SIGNALS


def examination(clock,views,mask,again,guard):
    from seafold_read import answer,freeze
    runs={}
    for mode in order(views,again):
        batches=views[mode]
        runs[mode]={}
        for key in order(batches,again):
            guard()
            group=batches[key]
            _,state=clock.advance(group["context"])
            start=freeze(state)
            record=dict(start=start,replies={})
            for k in order(group["branches"],again):
                lines=group["branches"][k]
                got,_=answer(clock,mask,lines,state.clone())
                record["replies"][k]=got
                assert start==freeze(state)
            runs[mode][key]=record
    return runs


def scripts():
    return dict(source_reader.scripts(),**{n:cache.sha(Path(__file__).with_name(n+".py").read_bytes())
               for n in ("ordernote_read","ordernote_grade","ordernote_cases")})


def consume(src,out,i,port,stage):
    import briar_read as r
    from briar_read import torch,w
    started=time.monotonic()
    assert stage in ("exam","repeat")
    f,mark=p.source_path(out,i,port)
    data=sys.stdin.buffer.read(cache.SIZE+1)
    cache.verify(data,mark)
    home=split(src,cache.mirror(out,f,data))
    dest=home/f"v2ordernote{i}"
    dest.mkdir(exist_ok=True)
    report=dest/(stage+".json")
    old=home/f"v2fieldkit{i}"
    a,b=(w.read(old/(part+".json"))["proof"] for part in ("exam","repeat"))
    assert a==b and a["scripts"]==source_reader.scripts()and mark==a["ref"]["whole"]
    earlier=w.stamp(a)
    again=stage=="repeat"
    if report.exists():
        check=w.read(report)["proof"]
        assert check["ref"]==a["ref"]and check["scripts"]==scripts()and check["source_record"]==earlier
        assert not again or check==w.read(dest/"exam.json")["proof"]
        return
    cache.local_wire(w,f,data)
    if port:from storyport_read import source
    else:source=r.source
    heat=[]
    def guard():
        heat.append(r.guard(home))
        assert time.monotonic()-started<3600 and torch.cuda.max_memory_allocated()<=r.k.LIMIT
    with torch.no_grad():
        guard()
        net,ref=source(home,i,"whole")
        assert ref==a["ref"] and mark==w.flat(net)
        clock=r.Clock(net,"cuda")
        ids=r.blue.b.encoder(home)
        tok=r.Tokenizer.from_file(str(home/"v2books/edition1/alphabet.json"))
        mask=torch.tensor(w.read(home/f"v2seafoldcourse{i}"/"queries.json")["legal"],dtype=torch.bool)
        assert w.stamp(mask.tolist())==a["mask"]and clock.proof==a["clock"]
        import ordernote_grade as grade
        q,packets=build.make(ids)
        assert c.stamp(q)==FIXED and c.stamp(packets)==INPUTS
        runs=examination(clock,packets,mask,again,guard)
        assert w.digest(old/"tapes.json")==a["tapes"]
        grade.reproduce(runs,w.read(old/"tapes.json"))
        all_rows=grade.grade(q,runs,tok,mask)
        guard()
        assert w.flat(net)==mark
        path=dest/"tapes.json"
        if not again and not path.exists():r.note(path,runs)
        assert w.read(path)==runs
        proof=dict(ref=ref,source_record=earlier,tapes=w.digest(path),signals=INPUTS,cases=FIXED,scripts=scripts(),
                   mask=a["mask"],steps=clock.ticks,clock=clock.proof,rows=all_rows)
        if again:assert proof==w.read(dest/"exam.json")["proof"]
        r.note(report,dict(proof=proof,seconds=time.monotonic()-started,peak=torch.cuda.max_memory_allocated(),
                           temperature=max(heat)))
        print("ORDERNOTE",i,stage,w.stamp(proof),clock.ticks,flush=True)


if __name__=="__main__":
    from study_yielding import Cooperative
    assert sys.flags.isolated and not sys.flags.optimize and len(sys.argv)in (4,5,6)
    src,out=map(Path,sys.argv[1:3])
    i=int(sys.argv[3])
    assert src==src.resolve() and out==out.resolve() and i in (1,2,3)
    assert len(sys.argv)==4 or sys.argv[4]in ("local","port")
    port=len(sys.argv)>4 and sys.argv[4]=="port"
    if len(sys.argv)==6:consume(src,out,i,port,sys.argv[5])
    else:
        f,mark=p.source_path(out,i,port)
        with Cooperative(f)as inp:data=inp.read()
        cache.verify(data,mark)
        for stage in ("exam","repeat"):
            cmd=[sys.executable,"-I","-B",str(Path(__file__).resolve()),str(src),str(out),str(i),
                 "port"if port else "local",stage]
            subprocess.run(cmd,input=data,check=True)
