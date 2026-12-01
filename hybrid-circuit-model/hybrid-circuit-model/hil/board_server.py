"""The board as an MCP server (stdio): draw, move a line, read the lines, lines off.

    <python> hil\\board_server.py            # the real board (COM5) and the PC's blue LINE IN
    <python> hil\\board_server.py --sim      # simulated board and line-in, no hardware
    <python> hil\\board_server.py --no-page  # don't open the drawing page in the browser

<python> needs numpy, pyserial, sounddevice and the `mcp` package (2.x); lfm3\\.venv has them all.
The 1 kHz loop runs inside this process (hil/board.py); callers send goals, never frames.
Calls and results are logged to logs\\board_server.jsonl.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Literal

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mcp.server.mcpserver import MCPServer  # noqa: E402

from hil.board import MAX_NET, Board  # noqa: E402

INSTRUCTIONS = (
    "Tools for a small analog-circuit model running on a ULX3S FPGA board. The circuit drives two real lines. "
    "Line 1 is the brightness line: its pulses get longer (brighter) or shorter (dimmer). "
    "Line 2 is the speed line: it pulses faster or slower. The lines steer a pen on a drawing page."
)


def build(board: Board) -> MCPServer:
    mcp = MCPServer(name="board", instructions=INSTRUCTIONS)

    @mcp.tool(description="Draw a shape on the drawing page with the pen that the board's two lines steer. "
                          "Takes about 30 seconds. Returns how well it was drawn.")
    def draw_shape(shape: Literal["circle", "square"],
                   size: Literal["small", "medium", "large"] = "medium") -> dict:
        return board.draw(shape, size)

    @mcp.tool(description="Move one of the board's two lines by command steps. Line 1 is the brightness line: "
                          "up makes it brighter (longer pulses), down makes it dimmer. Line 2 is the speed line: "
                          f"up makes it pulse faster, down slower. Each line goes at most {MAX_NET} steps either "
                          "way from rest.")
    def move_line(line: Literal[1, 2], direction: Literal["up", "down"], steps: int = 1) -> dict:
        return board.move(line, direction, steps)

    @mcp.tool(description="Measure the board's two lines now: line 1's brightness (duty, the % of each cycle its "
                          "pulse is on) and line 2's speed (pulses per second), and how far each is from rest.")
    def read_lines() -> dict:
        return board.read()

    @mcp.tool(description="Stop the circuit and switch both of the board's lines off (0 volts).")
    def lines_off() -> dict:
        return board.off()

    return mcp


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim", action="store_true", help="simulated board and line-in")
    ap.add_argument("--port", default="auto")
    ap.add_argument("--no-page", action="store_true", help="don't open the drawing page in the browser")
    args = ap.parse_args()
    board = Board(sim=args.sim, port=args.port, open_page=not (args.no_page or args.sim))
    try:
        build(board).run("stdio")
    finally:
        board.close()


if __name__ == "__main__":
    main()
