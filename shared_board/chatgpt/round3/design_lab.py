"""Design Lab. A teachable use for a picture in the same simulated studio."""
import argparse
from pathlib import Path
import sys
import tkinter as tk
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from current_lab import Lab,TAGS
from permit_cell import Companion,CHARGE


class DesignLab(Lab):
    title="Design Lab"
    prompts=("My badge uses dax.","What is my badge?","Point to my badge.","Draw my badge.")
    example_messages=(
        "This is a dax.","This is a wug.","My badge uses wug.",
        "Your badge uses wug.","What is my badge?","Change my badge to dax.",
        "Do not draw my badge.","What is your badge?","What is my badge?",
        "Call this daxil instead.","What is my badge?",
        "Point to my badge.","Draw my badge.")
    travel=len(example_messages)-2

    def example_turn(self):
        if not self.demo:
            return
        # Only stimulus, dot location and board visibility are scripted.
        # Selection, memory, speech and both kinds of motion use the live state.
        k={0:0,1:1,9:0}.get(self.stage)
        self.world.focus=None if k is None else self.world.slot[k]
        self.world.black=self.stage==self.travel+1
        self.buttons["black"].configure(text="Show" if self.world.black else "Hide")
        self.render()
        self.insert(self.example_messages[self.stage])
        self.send(True)

    def render(self):
        super().render()
        if not hasattr(self,"pad") or self.closed or self.future:
            return
        rows=(self.net.state[CHARGE][0]-.5).abs().amax(1)
        self.selection.set(f"{int((rows>0).sum())} choices   ·   "+self.selection.get().split("   ·   ")[0])


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--model",choices=TAGS,default="C1")
    cli.add_argument("--page",type=int,choices=(1,2,3),default=1)
    cli.add_argument("--test",action="store_true")
    args=cli.parse_args()
    torch.set_num_threads(1)
    try:
        net=Companion(args.model)
    except (OSError,ValueError,AssertionError):
        sys.exit("Missing or changed private weights. Please see DESIGN.md.")
    root=tk.Tk()
    if args.test:
        root.withdraw()
    ui=DesignLab(root,net,page=args.page-1)
    if args.test:
        from design_test import overview
        ui.testing=True
        try:
            check=overview(ui)
            print(args.model,check)
            if not check["passed"]:
                raise SystemExit(1)
        finally:
            ui.close()
    else:
        root.mainloop()


if __name__=="__main__":
    main()
