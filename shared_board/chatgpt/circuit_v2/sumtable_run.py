"""Recreate a SABLE writer, then ask one question from rest in each lane."""
import sys,os
from pathlib import Path
from time import monotonic
from collections import Counter
import torch
import numpy as np
from tokenizers import Tokenizer
sys.path.insert(0,str(Path(__file__).resolve().parent))
import sumtable_cases as deck
import foreshadow_cases as lessons
import sable_initial as init
from sable_initial import w,examiner,train,paths,unique,raw
from seafold_verify import decode
import local_headroom as room


def scripts():
    names=("sumtable_run","sumtable_cases","sable_read","sable_train","sable_cell",
           "sable_restore","sable_initial","seafold_read","seafold_verify","foreshadow_cases")
    return {n:w.digest(Path(__file__).with_name(n+".py"))for n in names}


def capture(p,encode):
    assert tuple(lessons.ASK_SUM[j]for j in (0,3,5))==deck.FRAMES[:3]
    assert deck.NUMBERS==lessons.NUMERALS
    assert deck.FRAMES[3].format("two","three")==lessons.root.DISTRACT
    labels=np.fromfile(p/"forecast.i16",dtype="<i2").reshape(1024,16,4,5)
    lines=np.fromfile(p/"dialogue.i16",dtype="<i2").reshape(1024,16,320)
    used=Counter()
    covered=Counter()
    answers=Counter()
    for row in lines.reshape(-1,320):
        tokens=row.tolist()
        for j in np.flatnonzero(row==1):
            k=tokens.index(3,j+1)
            assert row[k+1]==2 and k>j+1
            used[tuple(tokens[j+1:k])]+=1
    assert sum(used.values())==31744
    for x,y in lessons.MATH:
        for frame in lessons.ASK_SUM:
            n=used[tuple(encode(frame.format(deck.NUMBERS[x],deck.NUMBERS[y])))]
            covered[x,y]+=n
            answers[x+y]+=n
    assert all(covered[z]>0 for z in lessons.MATH)
    assert set(covered)=={(x,y)for f,x,y,g,q in deck.cards()if g=="seen"}
    assert sum(covered.values())<=int((labels[:,:,:,4]==1).sum())
    public=[]
    words=[]
    for f,x,y,g,q in deck.cards():
        ids=encode(q)
        hits=used[tuple(ids)]
        assert g=="seen"or not hits
        assert (answers[x+y]==0)==(g=="missing")
        public.append(dict(frame=f,x=x,y=y,group=g,count=hits,pair=covered[x,y],
                           total=answers[x+y],input=w.stamp(ids),n=len(ids)))
        words.append([0,1,*ids,3,2])
    return public,words


@torch.no_grad()
def run(h,i,arm,mode):
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()and i in (1,2,3)
    assert sys.flags.isolated and not sys.flags.optimize and mode in ("check","exam","replay")
    assert arm in examiner.STATES and examiner.N==12
    room.wait_disk(h)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start=monotonic()
    parent,practice,src,path=paths(h,i)
    p=path/("author_"+arm)
    loaded=w.read(p/"loaded.json")
    proof=w.read(p/"exam.json")["proof"]
    assert proof==w.read(p/"replay.json")["proof"]
    assert proof["arm"]==arm and proof["seed"]==i
    assert w.digest(p/"exam.json")==loaded["checked"]and loaded["equal"]==[1]*12
    info,course=train.source(parent,practice,"cpu")
    tok=Tokenizer.from_file(str(h/"v2books/edition1/alphabet.json"))
    encode=lambda q:[8+n for n in tok.encode(q).ids]
    panel,words=capture(practice,encode)
    original=w.read(practice/"branches.json")["later"]
    exact=[z for v,z in zip(panel,words)if (v["frame"],v["x"],v["y"])==(3,2,3)]
    assert len(exact)==1 and all(exact[0][1:]==x[2]for x in original)
    author=examiner.policy(parent,path,info,"cpu",arm)
    if arm=="original":init.original(author,i,info,proof,path)
    assert w.flat(author)==proof["net"]==loaded["identity"]
    clock=examiner.Clock(author,"cpu")
    legal=w.read(parent/"queries.json")["legal"]
    mask=torch.tensor(legal,dtype=torch.bool)
    print("ready",i,arm,mode,len(panel),sum(bool(z["count"])for z in panel),round(monotonic()-start,2),flush=True)
    output={}
    for batch in reversed(range(18))if mode=="replay"else range(18):
        if batch%3==0:room.wait_disk(h)
        quest=words[batch*12:batch*12+12]
        tape,_=examiner.answer(clock,mask,quest,None)
        assert len(list(decode(tape,tok,legal,12)))==12
        if mode=="check":
            assert tape==examiner.answer(clock,mask,quest,None)[0]
            print("repeated test batch",clock.ticks,flush=True)
            return
        output[str(batch)]=tape
        if len(output)%6==0:print("blocks",mode,i,arm,len(output),clock.ticks,round(monotonic()-start,2),flush=True)
    assert w.flat(author)==proof["net"]
    result=dict(seed=i,arm=arm,scripts=scripts(),proof=loaded["checked"],author=proof["net"],
              parent=w.digest(parent/"queries.json"),course=w.digest(practice/"deck.json"),
              wires=course["payload"]["dialogue.i16"],inputs=w.stamp(words),
              panels=panel,tapes=output,ticks=clock.ticks)
    target=h/f"v2sumtable{i}"/arm
    if mode=="exam":target.mkdir(parents=True,exist_ok=True)
    if mode=="replay":assert result==w.read(target/"exam.json")["proof"]
    file=target/(mode+".json")
    if file.exists():assert result==w.read(file)["proof"]
    else:unique(file,raw(dict(proof=result,seconds=monotonic()-start)))
    print("done",mode,i,arm,clock.ticks,round(monotonic()-start,2),flush=True)


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3],sys.argv[4])
