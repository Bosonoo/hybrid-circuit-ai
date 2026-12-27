"""Frozen route table and alternate token boundaries. No training."""
import sys,time,os,gc
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import study_volumes
import crosstown_read as r
from crosstown_read import torch,w,blue,tr,pack,Clock,guard,Tokenizer,note
import railword_cases as x
from book_affix import PAIRS


def pulls(clock,lines,mask):
    answers=[]
    for j in range(0,len(lines),114):
        group=lines[j:j+114]
        draw=group+[group[0]]*(114-len(group))
        answers.extend(tr.reply(clock,draw,mask)[:len(group)])
    return answers


def programs():
    return {k:w.digest(Path(__file__).with_name(k+".py"))for k in
            ("railword_read","railword_cases","crosstown_read","tramline_read","tramline_cases",
             "seafold_read","seafold_verify","book_rivet","book_affix","grover_cases")}


@torch.no_grad()
def examine(home,root,phase,i,a):
    assert phase in ("exam","repeat")
    rev=phase=="repeat"
    wall=time.monotonic()
    assert a in pack.ALLOW
    d=root/f"v2railword{i}"/a
    d.mkdir(parents=True,exist_ok=True)
    out=d/(phase+".json")
    tests=root/f"v2crosstown_eval{i}"/a
    origin=w.read(tests/"routes_exam.json")
    assert origin==w.read(tests/"routes_repeat.json")
    assert w.read(tests/"exam.json")["proof"]==w.read(tests/"repeat.json")["proof"]
    if out.exists():
        seen=w.read(out)["proof"]
        assert seen["ref"]==origin["ref"] and seen["code"]==programs()
        if rev:assert seen==w.read(d/"exam.json")["proof"]
        return
    guard(root)
    net,ref,_=r.identity(home,root,i,a)
    assert ref==origin["ref"]
    book=w.read(home/f"v2seafoldcourse{i}"/"queries.json")
    mask=torch.tensor(book["legal"],dtype=torch.bool)
    ids=blue.b.encoder(home)
    tok=Tokenizer.from_file(str(home/"v2books/edition1/alphabet.json"))
    letters=x.t.stations(ids)
    assert all((ids(" "+s)[0],ids(s)[0]) in PAIRS for s in x.t.LETTERS)
    assert set(letters).isdisjoint(v for row in x.t.pack(ids,0)for v in row)
    clock=Clock(net,"cuda")
    proof=dict(ref=ref,code=programs(),letters=letters,tokens=w.digest(home/"v2books/edition1/alphabet.json"),
               original=w.digest(tests/"routes_exam.json"),results={})
    for nt in (range(5,-1,-1) if rev else range(6)):
        m=x.MODES[nt]
        lines=[x.items(ids,tok.decode,m,j)for j in range(3)]
        codes=[None]*3
        for j in (range(2,-1,-1)if rev else range(3)):
            codes[j]=pulls(clock,lines[j],mask)
        if nt<4:
            z=origin["panels"][str(nt)]
            assert codes[2]==z["reply"]and x.t.c.seal(lines[2])==z["question"]
        marks,stats,_,_=x.examiner(codes,letters,m)
        proof["results"][m]=dict(marks=marks,stats=stats,input=w.stamp(lines),codes=codes)
        guard(root)
    proof["ticks"]=clock.ticks
    assert w.flat(net)==ref["whole"]
    if rev:assert proof==w.read(d/"exam.json")["proof"]
    note(out,dict(proof=proof,seconds=time.monotonic()-wall))
    checked=w.read(out)["proof"]
    print("RAILWORD",i,a,phase,[(k,q["marks"][2]["complete"],q["stats"]["held_strict"])
         for k,q in checked["results"].items()],flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    home,trial=map(Path,sys.argv[1:3])
    inputs=study_volumes.split(home,trial)
    for trialname in sys.argv[4:]:
        j,a=trialname.split("/")
        examine(inputs,trial,sys.argv[3],int(j),a)
        gc.collect()
        torch.cuda.empty_cache()
