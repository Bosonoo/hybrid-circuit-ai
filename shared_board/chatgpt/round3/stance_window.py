"""R3CANVASR and R3SCOPER. Use the speaker and the real pen after the lecture."""
import argparse
from pathlib import Path
import sys

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from canvas_cases import (Visit,STAGES,STYLES,N,PAIRS,TEACH,ASK,POINT,DRAW,PLACE,UNKNOWN,digest)
from canvas_exam import (run as canvas_exam,TAGS,say,capture,rewind,OUT)
from glyph_words import words,encode,REL
from choice_world import decision,package
from scope_exam import run as scope_exam,Setting
from stance_exam import Fresh,standard
from stance_forms import CANVAS_SALTS,SCOPE_SALTS,YES,NO,QUESTIONS
from stance_runtime import Inhibited,CODE

SCOPE="R3SCOPER"
CHECKS=(*STYLES,"new")
EITHER=("usual","unseen")


class Later(Visit):
    def __init__(self,salt,style):
        super().__init__(salt,"long" if style=="new" else style)
        if style!="new":
            return
        self.style=style
        for i,row in enumerate(self.rows):
            j=i%PAIRS
            for t,(stage,e) in enumerate(zip(STAGES,row,strict=True)):
                task={TEACH:"rename",POINT:"look",DRAW:"draw",PLACE:"couple"}.get(e.command)
                pick=(j+t)%8
                if stage=="wait":
                    e.text=NO["draw"][j%8].format(a=row[0].answer)
                elif e.command==ASK:
                    e.text=QUESTIONS[pick]
                elif task is not None:
                    tokens=words(e.text)
                    terms=[tokens[q] for q in e.role if q>=0]
                    if task=="couple":
                        fmt=YES[task][j//4].replace("left of",REL[j%4][0])
                    else:
                        fmt=YES[task][pick]
                    e.text=fmt.format(a=terms[0],c=terms[0],b=terms[-1])
                    e.role=tuple([words(e.text).index(v) for v in terms]+[-1]*(2-len(terms)))
                assert standard(e.text)==e.text and len(words(e.text))<=16
        for j in range(PAIRS):
            assert [e.text for e in self.rows[j][:18]]==[e.text for e in self.rows[j+PAIRS][:18]]
        # Pictures, cursor, targets and timing are exactly the same as in long.
        ids=encode([e.text for r in self.rows for e in r]).reshape_as(self.items.ids)
        role=torch.tensor([[e.role for e in r] for r in self.rows])
        self.items=self.items._replace(ids=ids,role=role)
        self.stamp=digest(*self.items,self.origin)


def deck(salt,style):
    lines,motifs=decision(salt,style,PAIRS)
    assert len(lines)==N and all(standard(e.text)==e.text for row in lines for e in row)
    return lines,package(lines,motifs)


def extra(s,doc,salt):
    records=doc.setdefault("familiar",{})
    for style in EITHER:
        key=f"{salt}_{style}"
        if key in records:
            continue
        lines,items=deck(salt,style)
        frame=items.rgb.to(s.dev)
        talk=lambda j:say(s,[row[j].text for row in lines],frame[:,j])
        s.begin()
        first=[talk(j) for j in range(4)]
        memory=capture(s)
        attempts={}
        for law in ("ordinary","cut"):
            rewind(s,memory)
            s.model.sight.connected=law=="ordinary"
            attempts[law]=[talk(j) for j in range(4,7)]
        s.model.sight.connected=True
        records[key]=dict(proof=digest(*items),initial=first,trials=attempts)


if __name__=="__main__":
    torch.set_num_threads(1)
    cli=argparse.ArgumentParser()
    cli.add_argument("--jobs",nargs="+",choices=TAGS,default=TAGS)
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--which",nargs="+",choices=("visit","scope","novel"),
                     default=["visit","scope","novel"])
    args=cli.parse_args()
    for tag in args.jobs:
        if "visit" in args.which:
            canvas_exam(tag,args.device,Inhibited,CODE,"I",CHECKS,CANVAS_SALTS,Later,extra)
        if "scope" in args.which:
            scope_exam(tag,args.device,Inhibited,SCOPE,Setting,SCOPE_SALTS)
        if "novel" in args.which:
            scope_exam(tag,args.device,Inhibited,SCOPE+"/fresh",Fresh,SCOPE_SALTS)
