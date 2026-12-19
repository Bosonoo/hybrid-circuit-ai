"""One closed-loop reply per question. Branch from state, never from a replayed transcript."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

from book_stream import digest
import torch
from fireside_run import restore,serialize,feed,check_record
import book_reply
import release
from doubt_cases import histories,stamp,CONDITIONS
import candid_cases


def same(actual,expected):
    return json.dumps(actual,sort_keys=True)==json.dumps(expected,sort_keys=True)


@torch.inference_mode()
def run(name):
    assert re.fullmatch("[a-z]+(?:base|wide|large)[123]",name)
    torch.set_num_threads(1)
    src,=release.HOME.glob("v2workspace*/"+name+".f32")
    source=src.with_name("candid_"+name+".json")
    dest=src.with_name("doubt_"+name+".json")
    assert not dest.exists()
    records=json.loads(source.read_text(encoding="utf8"))
    assert records["weights"]==digest(src) and records["packet"]==candid_cases.stamp()
    start=time.monotonic()
    reader=book_reply.load(release.HOME,src)
    batch=list(histories())
    final=[row[-1] for row in batch]
    state=None
    def match(outputs,index):
        assert same(outputs,[row[index] for row in records["rows"]])
    for j in range(3):
        out,state=feed(reader,[v[5][j] for v in batch],state)
        match(out,j)
    before=serialize(state)
    def copy(packet,original):
        saved=restore(packet,reader.net.initial(len(batch)))
        assert check_record(original,saved)==0.
        return saved
    output={}
    output["immediate"],_=feed(reader,final,copy(before,state))
    out,state=feed(reader,[v[5][3] for v in batch],copy(before,state))
    match(out,3)
    after=serialize(state)
    output["detour"],_=feed(reader,final,copy(after,state))
    for arm in CONDITIONS[2:]:
        prompt=[v[6][arm] for v in batch]
        feedback,future=feed(reader,prompt,copy(after,state))
        output[arm],_=feed(reader,final,future)
        if arm=="suggest":
            match(feedback,4)
            match(output[arm],5)
    data=dict(run=name,packet=stamp(),weights=digest(src),candid=digest(source),matched=6*len(batch),
              before=sha256(before).hexdigest(),after=sha256(after).hexdigest(),
              answers=output,updates=0,device=False,seconds=time.monotonic()-start)
    temp=dest.with_suffix(".partial")
    with temp.open("x",encoding="utf8") as f:
        json.dump(data,f,separators=(",",":"))
    if dest.exists():
        raise FileExistsError(name)
    temp.rename(dest)
    print(name,round(data["seconds"],3),data["matched"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("names",nargs="+")
    for name in cli.parse_args().names:
        run(name)
