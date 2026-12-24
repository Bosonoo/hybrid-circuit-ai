"""Marked application. A page is a real prior submission or a controlled ablation."""
from storymark_desk import Desk as Base
from scrollback_cell import FLAG,MORE,EARLIER,PAGE,STRIDE


class Desk(Base):
    def __init__(self,atlas,case,text):
        super().__init__(atlas,case,text)
        self.books=[]
        self.book=0
        self.offset=0
        self.access=1
        self.flips=[]
        z=case["scene"]
        a,b=(35+(41*z)%49,343+(97*z)%67),(724+(23*z)%48,349+(53*z)%65)
        self.arrows=[a,b]if z%2 else [b,a]

    def show(self,books,buttons=True):
        assert not self.flips and self.active and not self.focus
        self.access=int(buttons)
        self.books=list(books)or [""]
        self.leaf=self.books[0][:PAGE]
        self.changed=True

    def controls(self):
        if not self.books or not self.access:return (False,False)
        return self.offset+PAGE<len(self.books[self.book]),self.book+1<len(self.books)

    def render(self):
        rgb=super().render()
        if self.active and not(self.focus or self.done or self.withdrawn):
            rgb[308:323,335:465]=FLAG[len(self.flips)%2]
            for j,(x,y)in enumerate(self.arrows):
                if self.controls()[j]:
                    rgb[y-14:y+15,x-14:x+15]=(MORE,EARLIER)[j]
                    rgb[y-2:y+3,x-8:x+9]=255
                    rgb[y-7:y+8,x+3-10*j:x+8-10*j]=255
        return rgb

    def which(self):
        if self.active and not(self.focus or self.done or self.withdrawn):
            for j,(x,y)in enumerate(self.arrows):
                if self.controls()[j]and abs(self.x-x)<=14 and abs(self.y-y)<=14:return 52+j
        return super().which()

    def click(self,key):
        if key not in (52,53):return super().click(key)
        assert self.controls()[key-52] and not self.focus and self.sheet is None
        if key==52:self.offset+=STRIDE
        else:
            self.book+=1
            self.offset=0
        self.leaf=self.books[self.book][self.offset:self.offset+PAGE]
        self.applied+=1
        self.flips.append([self.time,key,self.book,self.offset])
        self.changed=True
