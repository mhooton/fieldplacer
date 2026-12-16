"""Draw the logo: moving the detector to bring comparison stars onto it.

    python docs/make_logo.py

Writes logo.svg and logo_small.svg (simpler, for browser tabs) in docs/_static/.
docs/images/logo.png is logo.svg drawn 512 pixels wide, for the README; redraw it by
hand if this changes.

The target is in the middle of the dashed detector, where it is alone. The solid one has
moved to take in three comparison stars. The stars are drawn as the detector sees them, in
pixels.
"""
from pathlib import Path

import numpy as np

NAVY = "#14213d"                        # this and the oranges match quoits and transitprimer
TARGET = [(0.0, NAVY), (0.18, "#6d3a36"), (0.38, "#c8602c"), (0.6, "#f08a35"),
          (0.8, "#fbb04f"), (1.0, "#ffe09a")]
COMPARISON = [(0.0, NAVY), (0.3, "#4b608c"), (0.6, "#93a3c2"), (1.0, "#f4f7fd")]
FRONT = "#1f3157"                       # the solid detector, in front of the dashed one
TARGET_IN_FRONT, COMPARISON_IN_FRONT = [(0.0, FRONT), *TARGET[1:]], [(0.0, FRONT), *COMPARISON[1:]]


def colour(value, levels):
    rgb = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for _, c in levels])
    return "#" + "".join(f"{round(np.interp(value, [v for v, _ in levels], channel)):02x}" for channel in rgb.T)


def star(x, y, pixel, width, levels, threshold=0.12):
    """A star as squares of the given size. Its width is the full width at half maximum, in pixels."""
    half = int(np.ceil(1.2 * width))
    squares = []
    for j in range(-half, half + 1):
        for i in range(-half, half + 1):
            value = 2 ** (-4 * (i ** 2 + j ** 2) / width ** 2)
            if value > threshold:
                c = colour(value, levels)
                # The thin outline closes the hairline gaps between neighbouring pixels
                squares.append(f'<rect x="{x + (i - 0.5) * pixel:.2f}" y="{y + (j - 0.5) * pixel:.2f}" '
                               f'width="{pixel}" height="{pixel}" fill="{c}" stroke="{c}" stroke-width=".2"/>')
    return "\n".join(squares)


def detector(x, y, side, style):
    return f'<rect x="{x}" y="{y}" width="{side}" height="{side}" rx="3" {style}/>'


def svg(*layers):
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128" role="img" aria-label="fieldplacer">
<circle cx="64" cy="64" r="60" fill="{NAVY}"/>
{chr(10).join(layers)}
</svg>
'''


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "_static"

    (out / "logo.svg").write_text(svg(
        detector(27, 41, 60, 'fill="none" stroke="#93a3c2" stroke-width="2.2" stroke-dasharray="5.5 4.4"'),
        star(25, 30, 2.2, 1.6, COMPARISON), star(105, 96, 2.2, 1.4, COMPARISON),
        detector(41.5, 26.5, 60, f'fill="{FRONT}" stroke="#f4f7fd" stroke-width="3.6"'),
        star(91, 38, 2.8, 3.0, COMPARISON_IN_FRONT), star(66, 37, 2.8, 2.2, COMPARISON_IN_FRONT),
        star(91, 64, 2.8, 2.5, COMPARISON_IN_FRONT), star(58, 70, 3.1, 3.7, TARGET_IN_FRONT)))

    (out / "logo_small.svg").write_text(svg(
        detector(29, 29, 70, f'fill="{FRONT}" stroke="#f4f7fd" stroke-width="7.5"'),
        star(80, 48, 7, 2.2, COMPARISON_IN_FRONT, 0.3),
        star(52, 76, 7, 2.9, TARGET_IN_FRONT, 0.2)))
    print(out)
