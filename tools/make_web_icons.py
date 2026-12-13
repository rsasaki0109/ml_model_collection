"""Draw the web demo's app icons (PWA manifest, home screen).

    python tools/make_web_icons.py            # writes web/icons/*.png

A blue-to-violet rounded square with a white flask and teal liquid; the
maskable and apple-touch variants are full-bleed squares with the glyph
inside the safe zone. Needs Pillow.
"""
import sys
from pathlib import Path
from PIL import Image, ImageDraw
out = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parent.parent / "web" / "icons")
S = 1024
def icon(maskable):
    bg = Image.new("RGB", (S, S))
    px = bg.load()
    a, b = (91, 140, 255), (139, 92, 246)
    for y in range(S):
        for x in range(S):
            t = (x + y) / (2 * S)
            px[x, y] = tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    mask = Image.new("L", (S, S), 0)
    md = ImageDraw.Draw(mask)
    if maskable: md.rectangle([0, 0, S, S], fill=255)
    else: md.rounded_rectangle([0, 0, S - 1, S - 1], radius=int(S * .22), fill=255)
    img.paste(bg, (0, 0), mask)
    d = ImageDraw.Draw(img)
    k = 0.72 if maskable else 1.0   # keep the glyph inside the maskable safe zone
    c = S / 2
    P = lambda x, y: (c + (x - c) * k, c + (y - c) * k)
    neck_l, neck_r, top, shoulder, bottom = 420, 604, 200, 470, 830
    body = [P(neck_l, top), P(neck_r, top), P(neck_r, shoulder), P(820, bottom - 40), P(780, bottom), P(244, bottom), P(204, bottom - 40), P(neck_l, shoulder)]
    d.polygon(body, fill=(255, 255, 255))
    d.rounded_rectangle([*P(380, 170), *P(644, 225)], radius=int(24 * k), fill=(255, 255, 255))
    liquid_y = 620
    # liquid: clip the body below liquid_y
    lm = Image.new("L", (S, S), 0)
    ImageDraw.Draw(lm).polygon(body, fill=255)
    cut = Image.new("L", (S, S), 0)
    ImageDraw.Draw(cut).rectangle([0, P(0, liquid_y)[1], S, S], fill=255)
    from PIL import ImageChops
    liq = ImageChops.multiply(lm, cut)
    inner = Image.new("RGBA", (S, S), (20, 200, 170, 255))
    img.paste(inner, (0, 0), liq)
    for (x, y, r) in [(450, 720, 34), (580, 680, 24), (520, 770, 18)]:
        cx, cy = P(x, y); rr = r * k
        d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=(255, 255, 255, 200))
    return img
std, msk = icon(False), icon(True)
for n, im, s in [("icon-192.png", std, 192), ("icon-512.png", std, 512), ("icon-maskable-512.png", msk, 512)]:
    im.resize((s, s), Image.LANCZOS).save(f"{out}/{n}", optimize=True)
# apple-touch-icon: opaque square (iOS rounds the corners itself)
msk.convert("RGB").resize((180, 180), Image.LANCZOS).save(f"{out}/apple-touch-icon.png", optimize=True)
