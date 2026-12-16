"""R3SHIFTR. Keep every actual step and pulse for the prior replay scorer."""
import argparse
import json
from pathlib import Path
import sys
import time

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from discharge_cell import (Discharge,scene,selected,load,LAWS,TAGS,SALTS,STYLES,
                            checksum,cross,OUT,CODE)


@torch.inference_mode()
def run(tag,dev):
    begin=int(time.time())
    cell=load(tag,dev)
    records={}
    for salt in SALTS:
        for style in STYLES:
            deck=scene(salt,style)
            inp=deck.to(dev)
            data={law:cross(Discharge(cell,law),inp) for law in LAWS if selected(law,style)}
            records[f"{salt}_{style}"]=dict(film=data,proof=deck.proof())
            print(tag,salt,style,int(time.time())-begin,flush=True)
    doc=dict(tag=tag,model=checksum(cell),started=begin,ended=int(time.time()),trials=records)
    dest=OUT/CODE
    dest.mkdir(parents=True,exist_ok=True)
    (dest/(tag+"_test.json")).write_text(json.dumps(doc,separators=(",",":"))+"\n",
                                         encoding="utf8",newline="\n")


if __name__=="__main__":
    torch.set_num_threads(1)
    cli=argparse.ArgumentParser()
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--jobs",nargs="+",choices=TAGS,required=True)
    arg=cli.parse_args()
    for tag in arg.jobs:
        run(tag,arg.device)
