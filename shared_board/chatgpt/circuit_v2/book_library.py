"""Read selected public numerical data shards at their verified revisions."""
from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_extra import public,activate

NEW={
    "shelf0":(("emozilla/pg19","d2f3c93e25bc848bd62bec2aa27a6bec14f4faf4"),"data/train-00000-of-00023-5263dc4323e881d2.parquet",298361951,"589252c8a3e870278db2b5d3f0da73e4845085e852cb024056c37b76d088ba41"),
    "shelf1":(("emozilla/pg19","d2f3c93e25bc848bd62bec2aa27a6bec14f4faf4"),"data/train-00001-of-00023-2b13c68dbeba63b5.parquet",304751053,"2e1872733cd492551e96a8faafc4493b432157d3e319ba44105f7ed0a90ba78d"),
    "shelf2":(("emozilla/pg19","d2f3c93e25bc848bd62bec2aa27a6bec14f4faf4"),"data/train-00002-of-00023-8e4dd6b70d51dfcf.parquet",263625307,"8138293ecaeb20d33395cdd5e738b7bdb8e30c0b9758940927769f0378751c04"),
    "requests":(("allenai/tulu-3-sft-personas-instruction-following","fe0c7d350c9b4542b8d829a6f1daa1c259f0ba0e"),"data/train-00000-of-00001.parquet",39171921,"19a16c5f1649d367f69899b3cfadbbeb5ffef91f24e20c6617588bdd87cd3e60"),
    "cosmos0":(("HuggingFaceTB/cosmopedia","0ae6ec63f91742bd2d1eaef4f02232c55d719385"),"data/stories/train-00000-of-00043.parquet",276785609,"c0c658bbe65657c4e03f4dd593e224ecf763c0a64a6dbe468b3cc3deacfc7a3c"),
    "cosmos1":(("HuggingFaceTB/cosmopedia","0ae6ec63f91742bd2d1eaef4f02232c55d719385"),"data/stories/train-00001-of-00043.parquet",276955951,"78e79f4de9300ce7b00e305665d065719a6688a263bf92d6d2e3256bdd4e98cf"),
    "cosmos2":(("HuggingFaceTB/cosmopedia","0ae6ec63f91742bd2d1eaef4f02232c55d719385"),"data/stories/train-00002-of-00043.parquet",276726814,"8d513eb1c273ecda161a8a3f76c03b80a76cd455bc439e32040abf612f037f1e"),
}


def sources():
    activate()
    public.SOURCES.update(NEW)


def records(name,columns=None):
    sys.path.insert(0,str(public.HOME/"v2textdeps"))
    import pyarrow.parquet as pq
    for rows in pq.ParquetFile(public.check(name)).iter_batches(batch_size=4 if name.startswith("shelf") else 128,columns=columns,use_threads=False):
        yield from rows.to_pylist()


if __name__=="__main__":
    sources()
    cli=argparse.ArgumentParser()
    cli.add_argument("parts",nargs="+",choices=list(NEW))
    args=cli.parse_args()
    for key in args.parts:
        public.receive(key)
        print(key,sorted(next(records(key))),flush=True)
