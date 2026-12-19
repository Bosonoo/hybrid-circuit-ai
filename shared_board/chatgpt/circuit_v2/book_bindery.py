"""Prepare two training-only corpora for QUARTZ, with no inference hooks."""
from collections import Counter
from pathlib import Path
from random import Random
import sys
import argparse
sys.path.insert(0,str(Path(__file__).resolve().parent))

from book_mix import make
import bindery_scenes as pool
from bindery_visits import enough,oldstory,job,pad
import book_dispatch as dispatch
from book_salon import ROOT,Tokenizer,activate
from book_lantern import permitted,short
from book_shelves import load

SALT=62533164
PARTS={"volumes":(2,3200000),"errands":(3,6000000)}


def volumes(r):
    stock=list(pool.rows())
    r.shuffle(stock)
    for obj in stock:
        if "visit" in obj:
            yield obj["tag"],dispatch.Plain(obj["visit"])
            continue
        for _ in range(10):
            v=oldstory(r,obj)
            if enough(v):
                yield obj["tag"]+("_late" if obj["late"] else "_early"),v
                break
    # Fill any remaining practice only with the earlier filtered short
    # story course. No wrapping a passage or making a new author split.
    for _,v in short(r):
        yield "simple",dispatch.Plain(v)


def errands(r):
    earlier=dispatch.samples("dispatch",Counter())
    speech=dispatch.book_switch.examples("switch",Counter())
    while True:
        pick=r.randrange(12)
        if pick<2:
            yield "old",next(earlier)
        elif pick<3:
            yield "talk",dispatch.Plain(next(speech))
        else:
            yield job(r)


def samples(group,stats):
    r=Random(SALT+list(PARTS).index(group))
    allow=permitted()
    avoid=dispatch.book_switch.exclusions()
    stream=volumes(r) if group=="volumes" else errands(r)
    for tag,v in stream:
        screen=hasattr(v,"views")
        if screen and not enough(v):
            stats["geometry"]+=1
            continue
        if not pool.safe(v) or dispatch.excluded(v) or not allow(v) or avoid(v):
            stats["filtered"]+=1
            continue
        if screen:
            views=[("observation",f.light) for tape in v.views for f in tape if f.light]
            if not pool.safe(views):
                stats["held_screen"]+=1
                continue
            stats["screen"]+=1
            stats["observations"]+=len(views)
            stats["actions"]+=sum(len(tape)-1 for tape in v.views)
        assert len(v)%2==0 and all(w==("user","assistant")[i%2] for i,(w,t) in enumerate(v))
        stats["visits_"+tag]+=1
        stats["multi"]+=len(v)>2
        stats["turns"]+=len(v)//2
        stats["over1200"]+=sum(len(t.split())>=1200 for w,t in v[1::2])
        stats["all_words"]+=sum(len(t.split()) for w,t in v[1::2])
        v.stat=stats,tag
        yield v


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("groups",nargs="+",choices=PARTS)
    args=p.parse_args()
    load()
    activate()
    codec=Tokenizer.from_file(str(ROOT/"alphabet.json"))
    for group in args.groups:
        count,part=PARTS[group]
        make(group,count,codec,part=part,sampler=samples,encoder=dispatch.encode)
