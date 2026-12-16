"""R3CURRENTR. The original window trials plus changes of location after reload."""
import argparse
from pathlib import Path
import sys
import tempfile
import tkinter as tk
from unittest.mock import patch
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from current_test import (TAGS,Lab,SEEDS,watch,grade,OUT,HOME,read,write,save)
from quiet_cell import LocalTrip

CODE="R3CURRENTR"
MORE=(817997,517711)


def run(tag):
    root=tk.Tk()
    root.withdraw()
    ui=Lab(root,LocalTrip(tag))
    ui.testing=True
    work=HOME/CODE
    work.mkdir(parents=True,exist_ok=True)
    try:
        trials=[]
        with tempfile.TemporaryDirectory(dir=work) as d:
            dest=Path(d)
            def local(key):
                return dest
            with patch("memory_session.private_folder",local),patch("studio_scene.private_folder",local):
                demo=watch(ui,SEEDS[0],0,dest,True)
                for style,salts in (("gate",SEEDS),("trade",MORE)):
                    for s in salts:
                        for j in range(3):
                            trials.append(watch(ui,s,j,dest,motion=style))
                            print(tag,s,j,flush=True)
        save(OUT/CODE/(tag+"_test.json"),
             dict(tag=tag,models=ui.net.parts,demo=demo,tests=trials))
    finally:
        ui.close()


def report():
    table=[]
    for tag in TAGS:
        doc=read(OUT/CODE/(tag+"_test.json"))
        earlier=read(OUT/"R3WAYR"/(tag+"_test.json"))
        assert doc["tag"]==tag and doc["models"]==earlier["models"]
        expected=[(kind,s,j) for kind,group in (("gate",SEEDS),("trade",MORE))
                  for s in group for j in range(3)]
        sequence=[(u.get("motion","gate"),u["salt"],u["page"]) for u in doc["tests"]]
        assert sequence==expected and doc["demo"]["example"]
        for t in (doc["demo"],*doc["tests"]):
            table.append(dict(model=tag[0],seed=int(tag[1]),salt=t["salt"],page=t["page"],
                         style="demo" if t["example"] else t.get("motion","gate"),
                         ticks=len(t["path"]),**grade(t)))
        print(tag,sum(a["passed"] for a in table[-13:]),"out of 13")
    write(OUT/CODE/"per_panel.csv",table)


if __name__=="__main__":
    torch.set_num_threads(1)
    parser=argparse.ArgumentParser()
    parser.add_argument("--jobs",nargs="+",choices=TAGS,default=())
    args=parser.parse_args()
    for tag in args.jobs:
        run(tag)
    if not args.jobs or set(args.jobs)==set(TAGS):
        report()
