"""BOOKMARK with additional page light and the original typing feedback."""
import torch
from bookmark_sheet import Bookmark
from typeset import scores,prototypes
from pad_launch import Launcher


def page(grey,fonts):
    assert grey.shape[-2:]==(128,128)
    raw=grey.reshape(-1,8,16,16,8).transpose(2,3).reshape(-1,128,16,8)
    v,s=scores(prototypes(raw),fonts).max(-1)
    return s,(v>.998).all(1)&(s<95).all(1)


class Frame(Bookmark):
    def panes(self,obs):
        assert obs.pixels.shape[-2:]==(128,256)
        main=obs._replace(pixels=obs.pixels[...,:128])
        return main,main.pixels[:,0]


class Margin(Frame):
    field_shapes=staticmethod(page)

    def panes(self,obs):
        return super().panes(obs)[0],obs.pixels[:,0,:,128:]


class Pages(Launcher):
    def start(self,net,views):
        s=super().start(net,views)
        return s._replace(lines=s.lines.new_zeros((self.n,2,128)))

    def see(self,base,s,mode):
        assert mode in ("self","twin","covered","clean")
        # Left side is unchanged including the echo of the last 16 characters.
        old=s._replace(lines=s.lines[:,:,-16:])
        obs,frame,permit=super().see(base,old,"clean")
        ink=s.lines[self.rows,s.screen%2]
        visible=(s.screen>=2)&(s.world.step>=2)
        if mode=="covered":
            # Cover only ink that predates the question, never new echo.
            added=(s.counts[:,1]-self.snapshot).clamp(0,128)
            old_cells=torch.arange(128)[None,:]<(128-added[:,None])
            ink=ink.masked_fill((s.screen==3)[:,None]&old_cells,0)
        glyph=self.atlas[self.font[:,None],ink*visible[:,None].long()]
        right=glyph.reshape(-1,8,16,16,8).transpose(2,3).reshape(-1,128,128)
        right=self.dark[:,None,None]+right*self.light[:,None,None]
        surface=torch.cat((frame,right),-1)
        return obs._replace(pixels=surface[:,None].expand(-1,3,-1,-1)),frame,permit


def install(s,lines):
    # Only for the independently scored preloaded control, once before power-on.
    if s.world.sheet.busy.any() or s.world.sheet.initiated.any() or s.counts.any():
        raise ValueError("preloaded pages must start at rest")
    assert len(lines)==len(s.lines)
    data=s.lines.clone()
    counts=s.counts.clone()
    for i,pair in enumerate(lines):
        assert len(pair)==2
        for j,text in enumerate(pair):
            assert 0<len(text)<=128 and text.isascii() and text.isprintable()
            data[i,j,-len(text):]=data.new_tensor([ord(v)-32 for v in text])
            counts[i,j]=len(text)
    return s._replace(lines=data,counts=counts)
