"""Optional training-only public writing sources. Data stay outside this checkout."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import books_source as public

INPUTS={
    "shortrequest":(("Travis-ML/ShortStory-SFT-jsonl","8051abeeb58c7b94177d42b00676f07173a718f3"),"data/train.jsonl",7182122,"2b324d4cf15b9ac809ad2c4186d7e104dc303d561d56460fa7a6b9b4d9ea1c70"),
    "writers":(("Crownelius/Creative_Writing_Multiturn_Enhanced","79485f2b126734e721758e1573efa6e3b27df5fe"),"data/train.jsonl",95852161,"2c5488018fab64a04127b7f11791939309f42d95b0e8f98f643cab970417b339"),
    "modernfiction":(("lemon07r/VellumK2T-Fiction-SFT-01","04fea672687337a9ead7cb30315890e41e38855b"),"dataset.jsonl",70958393,"011a82b7fa4c298ae014d53501d5d870550118e069e73d07018d004dd7d62ecf"),
}


def read(source):
    public.SOURCES.update(INPUTS)
    with public.check(source).open("r",encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("names",nargs="+",choices=tuple(INPUTS))
    parser.add_argument("--fetch",action="store_true")
    args=parser.parse_args()
    public.SOURCES.update(INPUTS)
    for key in args.names:
        if args.fetch:
            public.receive(key)
        row=next(read(key))
        print(key,sorted(row) if type(row) is dict else type(row).__name__,flush=True)


if __name__=="__main__":
    main()
