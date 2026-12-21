"""Generate the original synthetic technical screenshot used by vision fixture v1.
Requires Pillow and the DejaVu font family. The committed PNG is authoritative.
"""
from pathlib import Path
import argparse
from PIL import Image, ImageDraw, ImageFont

parser = argparse.ArgumentParser()
parser.add_argument("--font-dir", type=Path, default=Path("/usr/share/fonts/truetype/dejavu"))
parser.add_argument("--output", type=Path, default=Path(__file__).with_name("TechnicalDashboard-v1.png"))
args = parser.parse_args()

im = Image.new("RGB", (1280, 800), "#10151e")
d = ImageDraw.Draw(im)
F = lambda size, family="DejaVuSans": ImageFont.truetype(str(args.font_dir / (family + ".ttf")), size)
regular = lambda size: F(size)
bold = lambda size: F(size, "DejaVuSans-Bold")
mono = lambda size: F(size, "DejaVuSansMono")

def tx(x, y, content, font, color="#e5eaf2"):
    d.text((x, y), content, font=font, fill=color, anchor="lt")

def panel(x, y, w, h, fill="#19222f", border="#2c3b4d"):
    d.rounded_rectangle((x, y, x+w, y+h), radius=14, fill=fill, outline=border, width=1)

muted="#9daec1"
green="#6ee7a8"
red="#ff7889"
blue="#7fb7ff"
# Header
tx(42, 33, "INFERENCE LAB", bold(33))
tx(42, 78, "Build diagnostics / synthetic test fixture", regular(17), muted)
tx(920, 38, "Build ID", regular(16), muted)
tx(920, 62, "0B17-I05", mono(28), blue)
d.line((42, 115, 1238, 115), fill="#344253", width=1)

# KPI cards
for x in (42, 447, 852):
    panel(x, 139, 386, 112)
tx(62, 156, "BUILD STATUS", regular(16), muted)
tx(62, 188, "FAILED", bold(34), red)
tx(467, 156, "UNIT TESTS PASSED", regular(16), muted)
tx(467, 188, "7 / 8", bold(34))
tx(872, 156, "GPU POWER LIMIT", regular(16), muted)
tx(872, 188, "100 W", bold(34))

# GPU comparison
panel(42, 275, 1196, 235)
tx(64, 295, "Inference measurements", bold(23))
columns=[64, 330, 626, 917]
for x,label in zip(columns,["Run","Decode speed","Peak VRAM","Status"]):
    tx(x, 339, label, regular(16), muted)
d.line((64,366,1216,366), fill="#344253")
for y,row in zip([380,422,464], [
    ("Run A","41.8 t/s","7210 MiB","PASS"),
    ("Run B","59.2 t/s","7843 MiB","PASS"),
    ("Run C","14.7 t/s","7901 MiB","FAIL")
]):
    for i,(x,val) in enumerate(zip(columns,row)):
        color = (green if val=="PASS" else red) if i==3 else "#e5eaf2"
        if i==3:
            d.ellipse((x, y+3, x+14, y+17), fill=color)
            x+=24
        tx(x,y,val,bold(19) if i==3 else mono(20),color)
    if y!=464: d.line((64,y+30,1216,y+30),fill="#2b3848")
# Source snippet left and compiler output right
panel(42, 534, 704, 223)
panel(766, 534, 472, 223)
tx(64, 554, "Cache.cs", bold(21))
tx(645, 559, "C#", regular(15), muted)
d.line((64,585,724,585), fill="#344253")
code=[("16","public int Get(string key)"),("17","{"),("18","    return _cache[key]"),("19","}")]
for y,(no,line) in zip([600,634,668,702], code):
    if no=="18":
        d.rounded_rectangle((58,y-5,728,y+27),radius=6,fill="#3a2433")
    tx(70,y,no,mono(18),red if no=="18" else muted)
    tx(116,y,line,mono(19),red if no=="18" else "#dbe5f3")
tx(788,554,"Compiler output",bold(21))
d.line((788,585,1216,585),fill="#344253")
tx(788,600,"ERROR CS1002",bold(22),red)
tx(788,637,"Cache.cs : 18",mono(20))
tx(788,676,"; expected",mono(22),red)
tx(788,719,"1 error",regular(17),muted)
tx(42,773,"Fixture v1  |  All displayed values are synthetic.",regular(14),muted)
args.output.parent.mkdir(parents=True, exist_ok=True)
im.save(args.output,format="PNG",optimize=True)
