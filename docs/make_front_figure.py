"""Draw docs/images/front.png: what moving the target does for TRAPPIST-1 with SPIRIT.

    python docs/make_front_figure.py

Uses the precision map in examples/, and gets the stars from the Gaia archive, which can
take a few minutes.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from astropy.io import fits  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from fieldplacer.bad_pixel_handling import load_bad_pixel_map  # noqa: E402
from fieldplacer.comparison_star_selection import calculate_expansion_factor, stars_in_magnitude_range  # noqa: E402
from fieldplacer.config import load_config  # noqa: E402
from fieldplacer.coordinate_utils import create_wcs, propagate_to_now, sky_to_pixel  # noqa: E402
from fieldplacer.gaia_queries import get_field_jmag, get_target_properties  # noqa: E402
from fieldplacer.optimization import test_single_position  # noqa: E402
from fieldplacer.precision_models import prepare_model  # noqa: E402

TRAPPIST_1 = 2635476908753563008
INK, MUTED, GRID, BLUE, GREY = "#1f1f1e", "#6b6a66", "#e6e5e0", "#2a78d6", "#8a8984"
DOCS = Path(__file__).resolve().parent

run = next((DOCS.parent / "examples").glob(f"{TRAPPIST_1}_*"))
saved = json.loads((run / f"optimization_{TRAPPIST_1}.json").read_text())
precision_map, header = fits.getdata(next(run.glob("*.fits")), header=True)

config = load_config()
bad_pixels = load_bad_pixel_map(config)
width, height = (config["detector"][f"{side}_pixels"] for side in ("width", "height"))
radius, padding = config["aperture"]["radius_pixels"], config["detector"]["edge_padding_pixels"]
target = get_target_properties(TRAPPIST_1, config, config["use_local_db"])
ra, dec = propagate_to_now(target)
field = get_field_jmag(TRAPPIST_1, config, calculate_expansion_factor(config), config["use_local_db"],
                       max_mag=target["mag"] + config["comparison_star_limits"]["fainter_limit"])
model, stars = prepare_model(target, stars_in_magnitude_range(field, TRAPPIST_1, target["mag"], config), config)


def place(x, y):
    """Where the stars fall, and the result, with the target at a position on the detector."""
    result = test_single_position(x, y, ra, dec, stars, config, bad_pixels, width, height, radius, padding, model)
    return np.array(sky_to_pixel(stars["ra"], stars["dec"], create_wcs(ra, dec, x, y, config))), result


centre, best = (width / 2, height / 2), (saved["optimal_x"], saved["optimal_y"])
(positions, at_centre), (_, at_best) = place(*centre), place(*best)
offsets = (positions - np.array(centre)[:, None]) * config["detector"]["pixel_scale_arcsec"] / 60
print(f"Noise at the centre {at_centre['precision'] * 1e3:.3f}, at the best position {at_best['precision'] * 1e3:.3f} "
      f"(saved: {saved['precision'] * 1e3:.3f}) parts per thousand")
assert np.isclose(at_best["precision"], saved["precision"], rtol=1e-3)

plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED})
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 5.9), layout="constrained", width_ratios=[1, 1.13])

# The sky, with the target in the middle and the detector moving around it
used = np.isin(np.arange(len(stars)), at_best["selected_stars"])
sizes = 24 * 10 ** (-0.22 * (np.asarray(stars["mag"], dtype=float) - target["mag"] - 2))
left.scatter(*offsets[:, ~used], s=sizes[~used], color=GREY, lw=0)
left.scatter(*offsets[:, used], s=sizes[used], color=BLUE, lw=0, zorder=3)
left.scatter(0, 0, marker="*", s=300, color=INK, ec="white", lw=1, zorder=4)
left.annotate("target", (0, 0), (0, -12), textcoords="offset points", ha="center", va="top")
brightest = offsets[:, at_best["selected_stars"][0]]  # they are in order of brightness
left.annotate("bright star", brightest, (-9, -14), textcoords="offset points", ha="right", va="center")
scale = config["detector"]["pixel_scale_arcsec"] / 60
for (x, y), colour, style, name in ((centre, GREY, (0, (5, 4)), "target in the centre"), (best, BLUE, "-", "best position")):
    corner = -x * scale, -y * scale
    left.add_patch(plt.Rectangle(corner, width * scale, height * scale, fill=False, ec=colour, ls=style, lw=2, zorder=2))
    above = style != "-"
    left.annotate(name, (corner[0], corner[1] + (height * scale if above else 0)), (2, 5 if above else -5),
                  textcoords="offset points", va="bottom" if above else "top")
left.set(aspect="equal", xticks=[], yticks=[], xlim=(-4.35, 4.85), ylim=(-6.0, 5.5),
         xlabel="Blue: the comparison stars used in the best position")
for side in left.spines.values():
    side.set_color(GRID)
left.set_title("Where the detector could point", fontsize=11, loc="left")

# Predicted noise for every position of the target
spacing, first = header["GRIDSPAC"], header["APERTURE"] + header["EDGEPAD"]
rows, columns = precision_map.shape
extent = [first - spacing / 2, first + (columns - 0.5) * spacing, first - spacing / 2, first + (rows - 0.5) * spacing]
blues = LinearSegmentedColormap.from_list("blues", ["#0f3a73", "#2a78d6", "#86b6ec", "#c6dbf5"])
image = right.imshow(precision_map * 1e3, origin="lower", extent=extent, cmap=blues, vmin=0.4, vmax=1.2,
                     interpolation="nearest")
label = dict(textcoords="offset points", va="center", fontsize=11,
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.9))
for (x, y), marker, result, name in ((centre, "o", at_centre, "centre"), (best, "*", at_best, "best")):
    right.plot(x, y, marker, ms=15 if marker == "*" else 9, mfc="white", mec=INK, mew=1.2)
    right.annotate(f"{name}: {result['precision'] * 1e3:.2f}", (x, y), (12, 0), **label)
right.set(xlim=(0, width), ylim=(0, height), xlabel="Position of the target on the detector (pixels)\nWhite: bad pixels or the edge would be too close")
right.tick_params(length=0)
right.spines[:].set_color(GRID)
right.set_title("Predicted noise for each position of the target", fontsize=11, loc="left")
bar = fig.colorbar(image, ax=right, extend="max", aspect=30, pad=0.02)
bar.set_label("Noise in 10 minutes (parts per thousand)")
bar.outline.set_visible(False)
bar.ax.tick_params(length=0)

out = DOCS / "images" / "front.png"
fig.savefig(out, dpi=150, facecolor="white")
print(out)
