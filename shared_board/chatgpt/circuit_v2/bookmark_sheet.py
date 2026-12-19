"""BOOKMARK optical return current. One transition and one set of device outputs."""
import torch
from pad_sheet import PadSheet,votes
from typeset import prototypes,scores,part,replace


def strip(grey,prototypes_by_font):
    # The complete visible echo band is sixteen ordinary printed characters.
    raw=grey[:,112:128].reshape(-1,16,16,8).transpose(1,2)
    v,letters=scores(prototypes(raw),prototypes_by_font).max(-1)
    known=(v>.998).all(1)&(letters<95).all(1)
    return letters,known


class Bookmark(PadSheet):
    reads_field=True
    field_shapes=staticmethod(strip)

    def read_field(self,grey,state,piece,power,ix):
        letters,visible=self.field_shapes(grey[ix],self.type_shapes)
        rows={}
        for j in visible.nonzero().flatten().tolist():
            # The same internal conversion as for owner glyphs. Contact 7
            # segregates document light from owner input and key proposals.
            text="".join(chr(int(v)+32) for v in letters[j].tolist()).lstrip()
            if not text:
                continue
            seq=[7,*[v+8 for v in self.codec.encode(text).ids],7]
            rows.setdefault(len(seq),[]).append((j,seq))
        for n,batch in sorted(rows.items()):
            where=ix[[j for j,_ in batch]]
            seq=ix.new_tensor([s for _,s in batch])
            out,after=self.lex(seq,part(state,where))
            state=replace(state,after,where)
            k,p=votes(out[:,-1])
            piece=piece.index_copy(0,where,k)
            power=power.index_copy(0,where,p)
        return state,piece,power
