"""Draw lfm3\\lfm3.ico and put an "LFM3 Chat" shortcut on the desktop.

Run once with the venv:  lfm3\\.venv\\Scripts\\python.exe lfm3\\make_shortcut.py
"""
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ICON = HERE / "lfm3.ico"
PYTHONW = HERE / ".venv" / "Scripts" / "pythonw.exe"
APP = HERE / "app.py"


def draw_icon(size=256):
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    s = size / 256
    # speech bubble
    d.rounded_rectangle([16 * s, 28 * s, 240 * s, 196 * s], radius=48 * s, fill=(26, 95, 180, 255))
    d.polygon([(60 * s, 186 * s), (52 * s, 240 * s), (112 * s, 192 * s)], fill=(26, 95, 180, 255))
    # sound wave bars
    heights = [40, 76, 112, 76, 40]
    for i, h in enumerate(heights):
        x = 64 * s + i * 32 * s
        d.rounded_rectangle([x - 9 * s, (112 - h / 2) * s, x + 9 * s, (112 + h / 2) * s], radius=9 * s,
                            fill=(255, 255, 255, 255))
    return img


def main():
    draw_icon().save(ICON, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    ps = f"""
$desk = [Environment]::GetFolderPath('Desktop')
$s = (New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path $desk 'LFM3 Chat.lnk'))
$s.TargetPath = '{PYTHONW}'
$s.Arguments = '"{APP}"'
$s.WorkingDirectory = '{HERE}'
$s.IconLocation = '{ICON},0'
$s.Description = 'Talk to LFM3-Omni-2B locally, by text or voice'
$s.Save()
Write-Output (Join-Path $desk 'LFM3 Chat.lnk')
"""
    out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True)
    print(out.stdout.strip() or out.stderr.strip())


if __name__ == "__main__":
    main()
