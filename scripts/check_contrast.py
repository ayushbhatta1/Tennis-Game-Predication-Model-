"""Check WCAG contrast of the colour tokens in static/ui.css for both themes.

Usage: python scripts/check_contrast.py  (exits 1 if any pair fails)
"""
import re
import sys
from pathlib import Path

CSS = Path(__file__).resolve().parent.parent / "static" / "ui.css"
TEXT, UI = 4.5, 3.0  # small text; large text and UI parts

# (foreground, background, minimum ratio)
PAIRS = [
    ("text", "bg", TEXT), ("text", "card", TEXT), ("text", "surface-2", TEXT),
    ("text-dim", "card", TEXT), ("text-dim", "surface-2", TEXT),
    ("text-muted", "bg", TEXT), ("text-muted", "card", TEXT), ("text-muted", "surface-2", TEXT),
    ("green", "card", TEXT), ("red", "card", TEXT), ("yellow", "card", TEXT),
    ("blue", "card", TEXT), ("purple", "card", TEXT), ("orange", "card", TEXT),
    ("green", "surface-2", TEXT), ("yellow", "surface-2", TEXT),
    ("nn-home", "card", TEXT), ("nn-away", "card", TEXT),
    ("mega-home", "card", TEXT), ("mega-away", "card", TEXT),
    ("badge-pos-text", "badge-pos-bg", TEXT), ("badge-neg-text", "badge-neg-bg", TEXT),
    ("badge-warn-text", "badge-warn-bg", TEXT), ("badge-nn-text", "badge-nn-bg", TEXT),
    ("header-text", "header-bg", TEXT),
    ("header-text", "header-tint-predict", TEXT),
    ("header-text", "header-tint-backtest", TEXT),
    ("header-text", "header-tint-parlays", TEXT),
    # logo accent word: 1.3rem bold, which is large text
    ("green", "header-tint-predict", UI), ("purple", "header-tint-backtest", UI),
    ("orange", "header-tint-parlays", UI),
    ("on-accent", "green", TEXT), ("on-purple", "purple", TEXT), ("on-orange", "orange", TEXT),
    ("blue", "bg", UI), ("blue", "card", UI),  # focus outline
    ("border-strong", "card", UI),
]


def block(css, selector):
    m = re.search(re.escape(selector) + r"\s*\{([^}]*)\}", css)
    if not m:
        sys.exit(f"selector not found in {CSS.name}: {selector}")
    return dict(re.findall(r"--([\w-]+)\s*:\s*([^;]+);", m.group(1)))


def resolve(tokens, name, seen=()):
    value = tokens[name].strip()
    ref = re.fullmatch(r"var\(--([\w-]+)\)", value)
    if ref:
        if ref.group(1) in seen:
            sys.exit(f"circular token: {name}")
        return resolve(tokens, ref.group(1), seen + (name,))
    if not re.fullmatch(r"#[0-9a-fA-F]{6}", value):
        sys.exit(f"--{name} must be a #rrggbb colour, got {value!r}")
    return value


def luminance(hex_colour):
    channels = [int(hex_colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def ratio(fg, bg):
    a, b = sorted((luminance(fg), luminance(bg)), reverse=True)
    return (a + 0.05) / (b + 0.05)


def main():
    css = CSS.read_text(encoding="utf-8")
    dark = block(css, ":root")
    light = {**dark, **block(css, ':root[data-theme="light"]')}
    if block(css, ':root:not([data-theme="dark"])') != block(css, ':root[data-theme="light"]'):
        sys.exit("light tokens in the prefers-color-scheme block differ from [data-theme=light]")

    failures = 0
    for theme, tokens in (("dark", dark), ("light", light)):
        for fg, bg, minimum in PAIRS:
            r = ratio(resolve(tokens, fg), resolve(tokens, bg))
            ok = r >= minimum
            failures += not ok
            print(f"{'ok  ' if ok else 'FAIL'} {theme:5} --{fg} on --{bg}: {r:.2f} (min {minimum})")
    print(f"{failures} failing pair(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
