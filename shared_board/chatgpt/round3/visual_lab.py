"""A local, single-model visual workbench. No global input or display capture."""
import argparse
import sys
from pathlib import Path
import tkinter as tk

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from visual_circuit import TAG, Brain, Display, action, photo, save_private, snapshot_files

W, H = 1072, 726
INK, WHITE, BKG = "#172f37", "#ffffff", "#f3f4ef"
SEA, DARK, DEEP, MUTED = "#08675e", "#102b32", "#0b2027", "#4d6263"
MINT, SALMON, LIGHT, LINE = "#7aefd1", "#ffb263", "#d5eee7", "#d1dad5"


def diagram(c, x, y, w, h, code):
    # Six discrete motor outputs, fixed horizontal spacing.
    px = [x+i*w/5 for i in range(6)]
    py = [y+i*h/5 for i in range(6)]
    for u in px:
        c.line([u, y, u, y+h], "#2e4850", 1)
    for v in py:
        c.line([x, v, x+w, v], "#2e4850", 1)
    if code is not None:
        coords = []
        for j, level in enumerate(code):
            coords.extend([px[j], py[level]])
        c.line(coords, MINT, 3)
        for j, level in enumerate(code):
            c.dot(px[j], py[level], 4.2, WHITE)


class Window:
    def __init__(self, root, tag):
        self.root = root
        root.title("Visual memory   /   Hybrid Circuit AI")
        f = min(.94*root.winfo_screenwidth()/W, .88*root.winfo_screenheight()/H, 1.25)
        root.geometry(f"{round(W*f)}x{round(H*f)}")
        root.minsize(750, 510)
        self.cv = tk.Canvas(root, width=W, height=H, highlightthickness=0, bg=BKG)
        self.cv.pack(fill="both", expand=True)
        self.cv.bind("<Configure>", self.resize)
        self.cv.bind("<Button-1>", self.tap)
        self.cv.bind("<Motion>", self.over)
        root.bind("<Key>", self.shortcut)
        self.scale = 1.
        self.dx = self.dy = 0.
        self.targets = {}
        self.photos = []
        self.cards = Display(750853)
        self.brain = Brain(tag)
        self.word_id, self.pos = 0, 0
        self.options = self.cards.options
        self.scene = self.cards.layout()
        self.note = "Choose a picture and teach a word."
        self.heading = "Ready"
        self.detail = "No earlier examples in memory."
        self.command = ""
        self.last, self.picture, self.answer = None, None, None
        self.refresh()

    @property
    def word(self):
        return self.options[self.word_id]

    def resize(self, e):
        self.scale = min(e.width/W, e.height/H)
        self.dx = (e.width-W*self.scale)/2
        self.dy = (e.height-H*self.scale)/2
        if self.scale > .25:
            self.refresh()

    def coord(self, x, y):
        return x*self.scale+self.dx, y*self.scale+self.dy

    def box(self, x, y, w, h, color, stroke=None, r=10):
        a,b = self.coord(x, y)
        u,v = self.coord(x+w, y+h)
        r *= self.scale
        return self.cv.create_polygon(a+r,b, u-r,b, u,b, u,b+r, u,v-r, u,v,
                                      u-r,v, a+r,v, a,v, a,v-r, a,b+r, a,b,
                                      smooth=True, splinesteps=18, fill=color, outline=stroke or "",
                                      width=max(1, round(1.4*self.scale)))

    def dot(self, x, y, r, color):
        self.cv.create_oval(*self.coord(x-r,y-r), *self.coord(x+r,y+r), fill=color, outline="")

    def line(self, xy, color, size):
        coords = [self.coord(x, y) for x,y in zip(xy[::2], xy[1::2])]
        self.cv.create_line(*coords, fill=color, width=max(1, size*self.scale), joinstyle="round")

    def txt(self, x, y, value, size=15, color=INK, strong=False, anchor="w",
            family="Segoe UI", width=None):
        return self.cv.create_text(*self.coord(x,y), text=value, fill=color, anchor=anchor,
                                   width=round(width*self.scale) if width else 0,
                                   font=(family, -max(8, round(size*self.scale)), "bold" if strong else "normal"))

    def button(self, key, x, y, w, h, text, style="base"):
        bg, fg, ink = {"base": (WHITE, INK, LINE), "solid": (SEA, WHITE, SEA),
                       "cool": (LIGHT, SEA, LIGHT), "dark": (DARK, WHITE, DARK)}[style]
        self.box(x, y, w, h, bg, ink, 9)
        label = self.txt(x+w/2, y+h/2, text, 14, fg, True, "center")
        self.targets[key] = (x, y, x+w, y+h, label)

    def find_hit(self, e):
        x, y = (e.x-self.dx)/self.scale, (e.y-self.dy)/self.scale
        for key, (l, t, r, b, _) in self.targets.items():
            if l <= x <= r and t <= y <= b:
                return key
        return None

    def over(self, e):
        self.cv.configure(cursor="hand2" if self.find_hit(e) else "")

    def tap(self, e):
        key = self.find_hit(e)
        if key:
            self.do(key)

    def shortcut(self, e):
        key = dict(Left="prev", Right="next", Return="teach", space="shuffle",
                   f="find", n="reverse", d="draw", t="teach", g="gesture",
                   s="utter", **{"1":"pick0", "2":"pick1", "3":"pick2"}).get(e.keysym)
        if key:
            self.do(key)

    def memory_event(self, key):
        tag = self.brain.tag
        if key == "save":
            save_private(self.brain, "visual", tag)
            return "State saved locally. The cards stay on screen."
        if key == "load":
            path, _ = snapshot_files("visual", tag)
            if not path.is_file():
                return "No saved state for this model yet."
            self.brain.restore(path)
            return "State restored. The cards were left as they are."
        self.brain.clear()
        return "Live memory cleared. Any saved copy stays intact."

    def do(self, key):
        self.answer = None
        if key.startswith("pick"):
            self.pos = int(key[-1])
            self.note = "The amber outline selects a card. Send a lesson or ask for its name."
        elif key in ("next", "prev"):
            self.word_id = (self.word_id + (1 if key=="next" else -1)) % len(self.options)
            self.note = "Use the arrows to choose one of the 16 held-out words."
        elif key in ("shuffle", "change_card"):
            if key == "shuffle":
                self.cards.shuffle()
            else:
                self.cards.replace(self.pos)
            self.scene = self.cards.layout()
            self.note = "The display changed. No words or pixels have been sent yet."
        elif key in ("clear", "save", "load"):
            try:
                self.note = self.memory_event(key)
            except Exception:
                self.note = "State file unavailable or incompatible. The live state is unchanged."
            self.heading, self.detail, self.command = "Ready", "Send the next input when ready.", ""
            self.picture, self.last = None, None
        else:
            self.command, data, result = action(self.brain, self.cards, key, self.word, self.pos)
            point, word, pen = result
            self.last = data
            self.picture = None
            if key == "draw":
                self.picture = pen
                self.heading, self.detail = self.word, "Six predicted heights, joined in order."
                self.note = "The input was blank. The pen always attempts a drawing."
            elif key == "find":
                self.answer = point
                self.heading = "Unknown" if point == 3 else f"Window {point+1}"
                self.detail = "Window choice or refusal from the circuit."
                self.note = "The location comes directly from the model."
            elif key == "reverse":
                self.heading, self.detail = word, "Three predicted letters."
                self.note = "The spelling output always guesses, even for an untaught object."
            elif key in ("gesture", "utter"):
                self.heading, self.detail = "Sent", "One part of a lesson."
                self.note = "Send the other part on the next step. You can shuffle in between."
            else:
                self.heading, self.detail = "Sent", "This input carried a word and a mark."
                self.note = "Try shuffling the cards, then press Find or Draw."
        self.refresh()

    def patch(self, x, y, rgb, factor):
        image = tk.PhotoImage(master=self.root, data=photo(rgb, max(1, round(factor*self.scale))), format="PPM")
        self.photos.append(image)
        self.cv.create_image(*self.coord(x, y), image=image, anchor="center")

    def refresh(self):
        self.cv.delete("all")
        self.photos = []
        self.targets = {}
        self.box(0, 0, W, H, BKG, r=1)
        self.dot(38, 34, 5, SEA)
        self.txt(53, 34, "HYBRID CIRCUIT AI     /     VISUAL TEST", 12, SEA, True)
        self.txt(32, 75, "Teach the circuit a name", 31, INK, True)
        self.button("save", 686, 38, 103, 40, "Save state")
        self.button("load", 800, 38, 103, 40, "Restore")
        self.button("clear", 914, 38, 126, 40, "Clear memory")

        self.box(32, 111, 622, 312, WHITE, LINE, 17)
        self.txt(54, 143, "1    Choose a card", 19, INK, True)
        self.button("shuffle", 401, 124, 102, 38, "Shuffle", "cool")
        self.button("change_card", 513, 124, 119, 38, "New card")
        for i in range(3):
            a = 52+i*197
            accent = SALMON if self.pos==i else LINE
            self.box(a, 176, 188, 184, accent, r=12)
            self.box(a+3, 179, 182, 178, DEEP, r=10)
            self.patch(a+94, 267, self.scene[:, i*15:(i+1)*15], 10)
            self.targets["pick"+str(i)] = (a, 176, a+188, 360, None)
            self.txt(a+7, 388, "Window "+str(i+1), 15, INK, True)
            if self.answer == i:
                self.box(a+100, 375, 88, 26, LIGHT, r=6)
                self.txt(a+144, 388, "Found", 13, SEA, True, "center")
            elif self.pos == i:
                self.txt(a+179, 388, "Selected", 13, MUTED, anchor="e")

        self.box(32, 437, 622, 213, WHITE, LINE, 17)
        self.txt(54, 468, "2    Teach a word", 19, INK, True)
        self.txt(54, 497, "Choose one of 16 names the model never saw in training.", 14, MUTED)
        self.box(53, 518, 183, 50, BKG, LINE)
        self.button("prev", 53, 518, 42, 50, "<")
        self.txt(144, 542, self.word, 24, INK, True, "center", "Consolas")
        self.button("next", 194, 518, 42, 50, ">")
        self.button("teach", 250, 518, 181, 50, "Teach this name", "solid")
        self.button("change", 443, 518, 189, 50, "Correct this name")
        self.txt(54, 608, "Or send two steps", 15, MUTED, True)
        self.button("gesture", 250, 587, 181, 42, "Point only", "cool")
        self.button("utter", 443, 587, 189, 42, "Say name only", "cool")

        self.box(672, 111, 368, 539, DARK, r=17)
        self.txt(694, 143, "3    Ask the circuit", 19, WHITE, True)
        self.button("find", 694, 174, 99, 45, "Find", "cool")
        self.button("reverse", 801, 174, 109, 45, "Name card", "cool")
        self.button("draw", 918, 174, 100, 45, "Draw", "cool")
        self.txt(694, 251, self.command or "Last response", 16, MINT, True, family="Consolas")
        self.txt(694, 291, self.heading, 31, WHITE, True)
        self.txt(694, 324, self.detail, 14, "#d3e7e4")
        self.box(694, 347, 324, 150, DEEP, r=10)
        if self.picture is not None:
            diagram(self, 722, 369, 268, 106, self.picture)
        elif self.last is not None:
            self.patch(856, 419, self.last, 6)
        else:
            self.txt(856, 407, "Model input", 18, MINT, True, "center")
            self.txt(856, 437, "Three windows of 15 x 15 pixels", 14, WHITE, anchor="center")
        label = "OUTPUT    /    BLANK INPUT" if self.picture is not None else "INPUT    /    ACTUAL PIXELS"
        self.txt(694, 516, label, 11, "#c3d9d5", True)
        self.line([694, 540, 1018, 540], "#355258", 1)
        self.txt(694, 564, "Link activity", 14, WHITE, True)
        self.txt(1018, 564, "4 heads, 64 rows each", 13, "#bed5d1", anchor="e")
        matrix = self.brain.state.links[0, :, :, -1].tolist()
        for j, row in enumerate(matrix):
            for i, strength in enumerate(row):
                u = min(1, max(0, strength))
                color = "#%02x%02x%02x" % tuple(round(c+(v-c)*u) for c,v in
                                                 zip((46,77,81),(122,239,209)))
                x,y = self.coord(696+5*i, 584+10*j)
                self.cv.create_rectangle(x, y, x+3.8*self.scale, y+7*self.scale, fill=color, outline="")
        self.txt(34, 685, self.note, 15, INK)
        self.txt(1038, 685, "Local CPU    /    "+self.brain.tag+" D", 13, MUTED, anchor="e")

    def inspect(self):
        # Headless geometry checks on visible elements, no screenshot files.
        self.root.update_idletasks()
        for key, (x,y,u,v,k) in self.targets.items():
            if k is None:
                continue
            left, top, right, bottom = self.cv.bbox(k)
            a,b = self.coord(x,y)
            c,d = self.coord(u,v)
            assert a <= left <= right <= c and b <= top <= bottom <= d, key
        for item in self.cv.find_all():
            if self.cv.type(item) == "text":
                a,b,c,d = self.cv.bbox(item)
                assert 0 <= a < c <= W*self.scale+2*self.dx and 0 <= b < d <= H*self.scale+2*self.dy


def smoke(root, window):
    import tempfile
    import visual_circuit
    # Save and load in an isolated test directory, never the user's save.
    private = visual_circuit.HOME
    with tempfile.TemporaryDirectory(dir=private) as tmp:
        visual_circuit.HOME = Path(tmp)
        try:
            for width in (790, 1072, 1340):
                window.resize(type("E", (), dict(width=width, height=round(width*H/W))))
                window.inspect()
                for button in ("clear", "pick0", "teach", "next", "pick1", "gesture", "utter",
                               "pick2", "shuffle", "prev", "find", "reverse", "draw", "save",
                               "change_card", "change", "clear", "load"):
                    assert button in window.targets
                    window.do(button)
                    window.inspect()
                assert "restored" in window.note
        finally:
            visual_circuit.HOME = private
    root.destroy()
    print("Display checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--model", choices=[f+"PE"+s for s in "123" for f in "CG"], default=TAG)
    args = parser.parse_args()
    torch.set_num_threads(1)
    main = tk.Tk()
    main.withdraw()
    app = Window(main, args.model)
    if args.test:
        smoke(main, app)
    else:
        main.deiconify()
        main.mainloop()
