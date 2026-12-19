"""Test memory of a voluntary choice, and of words in an actual generation.

The options are delivered only in the first question. There is no answer
lookup and no re-entry of saved excerpts when the model answers a question.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from afterword_cases import cases,LIMITS,SALTS,TEMPERATURE,QUESTIONS,stamp
import book_reply
from book_stream import digest
from fireside_run import serialize,restore,check_record
import vellum_run
import vellum_cases
import release


def ask(reader,questions,state,limit,temp=0.,salt=0):
    codes=[([0] if state is None else [])+[1,*reader.tokens(s),3,2] for s in questions]
    reader.decode=lambda ids:ids
    return reader.generate(codes,state,limit,temp,salt)


def branch(reader,new):
    first,echo,body,recall=zip(*(q for _,q in cases()),strict=True)
    result=[]
    for salt in SALTS:
        response,state=ask(reader,first,None,LIMITS[0],TEMPERATURE,salt)
        original=serialize(state)
        instant,left=ask(reader,echo,state,LIMITS[1])
        saved=new()
        copy=restore(original,saved.net.initial(len(first)))
        replay,right=ask(saved,echo,copy,LIMITS[1])
        proof=dict(identical=sum(i==j for i,j in zip(instant,replay,strict=True)),state=check_record(state,copy),
                   after=check_record(left,right),mark=sha256(original).hexdigest(),bytes=len(original))
        del saved,left,right,copy
        written,later=ask(reader,body,state,LIMITS[2])
        remembered,_=ask(reader,recall,later,LIMITS[3])
        result.append(dict(salt=salt,proof=proof,choose=response,echo=instant,body=written,recall=remembered))
    return result


def actual(reader,archive):
    # Generate independently at the frozen salt once more and require byte-for-byte
    # equality before asking. No text from the archive is passed to the circuit.
    questions=tuple(q[0] for q in vellum_cases.tests())
    actual,state=vellum_run.respond(reader,questions,None,vellum_cases.LIMITS[0],.8)
    if actual!=archive["results"]["long"]:
        raise RuntimeError("different story")
    answers=[]
    for question in QUESTIONS:
        queries=[question]*len(actual)
        retained,_=ask(reader,queries,state,16)
        empty,_=ask(reader,queries,None,16)
        answers.append(dict(live=retained,empty=empty))
    return dict(answers=answers,packet=archive["packet"],identical=len(questions))


@torch.inference_mode()
def evaluate(run,stories):
    assert re.fullmatch("[a-z]+(?:base|wide|large)[123]",run)
    torch.set_num_threads(1)
    start=time.monotonic()
    file,=release.HOME.glob("v2workspace*/"+run+".f32")
    target=file.with_name(("actual_" if stories else "afterword_")+run+".json")
    if target.exists():
        raise FileExistsError(run)
    def load():
        return book_reply.load(release.HOME,file)
    model=load()
    mark=digest(file)
    if stories:
        source=file.with_name("vellum_"+run+".json")
        d=json.loads(source.read_text(encoding="utf8"))
        assert d["weights"]==mark and d["packet"]==vellum_cases.stamp()
        result=actual(model,d)
    else:
        result=branch(model,load)
    doc=dict(run=run,packet=stamp(),weights=mark,results=result,stories=stories,
             seconds=time.monotonic()-start,updates=0,device=False)
    p=target.with_suffix(".partial")
    with p.open("x",encoding="utf8") as stream:
        json.dump(doc,stream,separators=(",",":"),allow_nan=False)
    if target.exists():
        raise FileExistsError(run)
    p.rename(target)
    print(run,"story" if stories else "choice",round(doc["seconds"],2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--stories",action="store_true")
    args=p.parse_args()
    evaluate(args.run,args.stories)
