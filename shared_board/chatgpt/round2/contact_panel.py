"""An application-local panel of clickable Tk canvas images.

Only the control's image pixels are sent to the circuit. No reading of
the system screen, events sent to other windows, or saved image files.
The contact handler is part of this application. It can observe the
generated pointer and button state but cannot affect the agent's state.
"""
import numpy as np


def tile(colour,style):
    rx,ry = ((8,5),(6,6),(7,5),(9,6))[style]
    y,x = np.mgrid[-ry:ry+1,-rx:rx+1]
    u,v = np.abs(x)/rx,np.abs(y)/ry
    edges = (np.maximum(u,v),np.hypot(u,v),u+v,(u**4+v**4)**.25)
    edge = edges[style]
    inside = edge<.91
    rim = (edge<=1.0001)&~inside
    pattern = .4+.6*((x*x+3*y*y+style)%4)/3.
    image = np.zeros((*x.shape,3),np.uint8)
    image[rim] = (81,81,81)
    for c in range(3):
        values = 215.+37.*pattern if colour==c else 18.+8.*pattern
        image[:,:,c][inside] = np.round(values[inside]).astype(np.uint8)
    return image


class Panel:
    """Use a specific canvas, usually inside a withdrawn Tk window."""
    def __init__(self,root,canvas):
        import tkinter as tk
        self.root,self.surface = root,canvas
        self.images = {}
        for style in range(4):
            for colour in range(3):
                v = tile(colour,style)
                h,w = v.shape[:2]
                data = f"P6\n{w} {h}\n255\n".encode()+v.tobytes()
                img = tk.PhotoImage(master=root,data=data,format="ppm")
                self.images[colour,style] = img
        self.held = None

    def set_up(self,xy,styles):
        self.held = None
        self.surface.delete("buttons")
        self.controls = {}
        rgb = np.zeros((128,128,3),np.uint8)
        for k,(point,style) in enumerate(zip(xy,styles)):
            x,y = map(int,point)
            item = self.surface.create_image(x,y,image=self.images[k,style],
                                             tags=("buttons",f"choice{k}"))
            self.controls[item] = k
            # Use the bytes and bounding box of the actual Tk control.
            x0,y0,x1,y1 = self.surface.bbox(item)
            name = self.surface.itemcget(item,"image")
            data = self.root.tk.call(name,"data","-format","ppm")
            header = f"P6\n{x1-x0} {y1-y0}\n255\n".encode()
            assert data.startswith(header) and 0<=x0<x1<=128 and 0<=y0<y1<=128
            array = np.frombuffer(data,dtype=np.uint8,offset=len(header)).reshape(y1-y0,x1-x0,3)
            assert np.array_equal(array,tile(k,style))
            assert not rgb[y0:y1,x0:x1].any()
            rgb[y0:y1,x0:x1] = array
        return rgb

    def hit(self,point):
        x,y = map(float,point)
        for item in reversed(self.surface.find_overlapping(x,y,x,y)):
            if item in self.controls:
                return self.controls[item]
        return None

    def press(self,point):
        self.held = self.hit(point)

    def release(self,point):
        old,self.held = self.held,None
        return old if old==self.hit(point) else None

    def replay(self,path):
        self.held = None
        pressed = False
        chosen = []
        for x,y,move,down in path:
            if down and not pressed:
                self.press((x,y))
            elif pressed and not down:
                value = self.release((x,y))
                if value is not None:
                    chosen.append(value)
            pressed = bool(down)
        return chosen


class Hidden:
    def __enter__(self):
        import tkinter as tk
        self.root = tk.Tk()
        self.root.withdraw()
        assert self.root.state()=="withdrawn"
        canvas = tk.Canvas(self.root,width=128,height=128,highlightthickness=0,borderwidth=0,
                           background="black")
        canvas.pack()
        return Panel(self.root,canvas)

    def __exit__(self,*err):
        self.root.destroy()
