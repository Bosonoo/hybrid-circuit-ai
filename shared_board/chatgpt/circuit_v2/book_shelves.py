"""Pinned additions to the local PG-19 practice and author-reserved sets."""
from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

from book_chapters import chapters,stage
from book_library import public,sources

SOURCE=("emozilla/pg19","d2f3c93e25bc848bd62bec2aa27a6bec14f4faf4")
ADDITIONS={
    "shelf3":(SOURCE,"data/train-00003-of-00023-e7f0ba0d3c2eb6c0.parquet",263120767,"a8667487ba7cce1894211efde87b343f438ae5fb7da590ca4280bddab2a333d0"),
    "shelf4":(SOURCE,"data/train-00004-of-00023-3f9e7e096fa07f4b.parquet",277423070,"12aedf1e63224370c98cc3ee0850cc870d814759d3c980876cffec132d9c790e"),
    "shelf5":(SOURCE,"data/train-00005-of-00023-87dece6a0ab708e8.parquet",299176736,"047e8d8d9609a57bff14be4091d9226cebe5fab59f504eb3e5a917c8f69df5ac"),
    "shelf6":(SOURCE,"data/train-00006-of-00023-c50fea56d0518a87.parquet",286125549,"d4d8e090b8dd808dad686d93ea1309221edfbff3e412bb5da76a1f28108a7f5a"),
    "shelf7":(SOURCE,"data/train-00007-of-00023-e9fea5c158e172e2.parquet",297760061,"7dc048a9b88a7ed1ebb36f2c7f666d29686439a06396b87b2275234fc44c9fac"),
    "shelf8":(SOURCE,"data/train-00008-of-00023-275017526d706c9d.parquet",299631793,"301391ea8dd506cef0b5ce71a540996895c983b2c225c18ef5a3ee6509051c3b"),
}
SHELVES=tuple("shelf"+str(j) for j in range(9))


def load():
    sources()
    public.SOURCES.update(ADDITIONS)


def audit():
    # Author grouping is by credited string, not a resolution of pseudonyms.
    a,b=[[x["author"] for x in chapters(SHELVES,flag)] for flag in (False,True)]
    common=set(a)&set(b)
    assert not common
    print("practice",len(a),len(set(a)),"reserved",len(b),len(set(b)),"overlap",len(common))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parts",nargs="+",choices=tuple(ADDITIONS)+("audit",))
    load()
    for key in parser.parse_args().parts:
        if key=="audit":
            audit()
            continue
        public.receive(key)
        dest=public.HOME/"v2books"/(key+"_chapters.jsonl")
        if not dest.exists():
            stage(key)
        print("practice chapters",key,sum(1 for _ in chapters((key,))),flush=True)
