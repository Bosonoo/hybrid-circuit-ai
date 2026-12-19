"""Only messages reach the circuit. Evaluate the same weights on both histories."""
import argparse
import json
from pathlib import Path
import sys
import time
import re
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import book_reply
import release
from book_stream import digest
from candid_cases import stamp,visits
from fireside_run import conversation


def evaluate(run):
    assert re.fullmatch("[a-z]+(?:base|wide|large)[123]",run)
    torch.set_num_threads(1)
    file,=release.HOME.glob("v2workspace*/"+run+".f32")
    target=file.with_name("candid_"+run+".json")
    if target.exists():
        raise FileExistsError("preserve observations")
    start=time.monotonic()
    def reader():
        return book_reply.load(release.HOME,file)
    questions=[[q for q,_ in history] for _,_,history in visits()]
    rows,proof=conversation(reader(),reader,questions)
    payload=dict(run=run,rows=rows,restart=proof,packet=stamp(),weights=digest(file),
                 seconds=time.monotonic()-start,updates=0,device=False)
    tmp=target.with_suffix(".partial")
    with tmp.open("x",encoding="utf8") as f:
        json.dump(payload,f,separators=(",",":"))
    if target.exists():
        raise FileExistsError("concurrent evaluation")
    tmp.rename(target)
    print("CANDID",run,len(rows),round(payload["seconds"],3))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("run",nargs="+")
    for name in cli.parse_args().run:
        evaluate(name)
