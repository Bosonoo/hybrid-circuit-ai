"""R3PORTR and R3PORTB. Original protocol, then more unfamiliar expressions."""
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from port_exam import main
from permit_cell import Companion,CODE,SALTS,BLIND_CODE,BLIND_SALTS
from port_world import Visit,PAIRS,message,text,standard,encode,fingerprint,KINDS
from fork_world import BLIND,NEGATIVE,words


class Blind(Visit):
    def __init__(self,salt):
        super().__init__(salt)
        fresh=self.prompt["fresh"]
        for j,row in enumerate(self.rows[:PAIRS]*2):
            k=j%PAIRS
            key,other,sibling,_,_,_=message("fresh",j)
            a,b,c=[row[i].answer for i in range(3)]
            goal=(a,b)[j//PAIRS]
            def line(task,num,who=key,v="",deny=False):
                forms=(NEGATIVE if deny else BLIND)[task]
                q=text(forms[(k+num)%len(forms)],who,v)
                assert standard(q)==q and len(words(q))<=16
                return q
            replacements=(
                line(1,0),line(0,0,key,c,True),line(0,0,key,c),line(0,1,other,b),
                line(0,2,sibling,a),line(1,1),line(0,3,key,goal),line(0,1,key,c,True),
                line(0,2,sibling,c,True),line(1,2,other),line(1,3,sibling),line(1,4),
                line(3,0,deny=True),line(2,1,deny=True),row[13].text,
                line(1,5),line(2,0),line(3,0))
            for i,(_,s) in enumerate(zip(KINDS,replacements,strict=True)):
                fresh[i][j]=s
        for i,row in enumerate(fresh):
            assert all((x!=y)==(KINDS[i]=="change") for x,y in zip(row[:PAIRS],row[PAIRS:]))
        self.stamp=fingerprint(self.begin,self.rename,self.pictures,self.layout,self.rgb,self.shift,
              *(encode(q) for panel in self.prompt.values() for q in panel),*(encode(q) for q in self.study))


if __name__=="__main__":
    main(make=Companion,code=CODE,salts=SALTS)
    main(make=Companion,code=BLIND_CODE,salts=BLIND_SALTS,design=Blind)
