# Several targets at once

To observe several targets in one field, give them together with `--group`. Fieldplacer finds the one pointing that suits them best:

```bash
fieldplacer --group 604917728138508160 604917831219174528 604920962249663360 --save --viz
fieldplacer --group cluster.txt --save --viz
```

This is different from `--batch`, which finds a separate position for each target in a list.

By default, it assumes differential photometry and looks for comparison stars for every target. For absolute photometry, add `--absolute`, and it only needs the targets themselves. This also works for a single target.

![The SPIRIT detector with its bad pixels, and where ten stars in the cluster M67 fall. Eight are observed cleanly in 2.02 s exposures. One is off the edge of the detector, and one is too bright.](images/group.png)

*Ten stars in the open cluster M67 with the SPIRIT camera, from the [examples](https://github.com/mhooton/fieldplacer/tree/main/examples).*

## The list of targets

Give Gaia DR2 IDs on the command line, or a file with one on each line. A second column can give a target's **weight**, which is how many ordinary targets it is worth. Without one, a target counts as 1:

```
# Gaia DR2 ID       weight
604917728138508160  3
604917831219174528
604920962249663360
```

Lists made for `--batch` work too. In a table with `|` between its columns, the IDs must be in a column called `GAIA_ID`, and weights can be in one called `WEIGHT`.

## How the pointing is chosen

Each of these only decides between pointings that are equal in all of those before it:

1. **Most targets observed cleanly.** Their apertures must be on the detector with no bad pixels, and they must not be too bright for the exposure time. If you give `--snr`, they must also reach it.
2. **Most targets on the detector**, not counting any that saturate. A target on a bad pixel may still give useful data, if the pixel can be corrected or recovers. A target off the detector never will.
3. **Longest exposure time**, with `--exposure most`.
4. **Fewest targets with bad pixels**, then the least light on those pixels. One at the edge of a star matters less than one in the middle.
5. **Lowest noise from comparison stars**, averaged over the targets. This is not used with `--absolute`.
6. **Largest distance from a bad pixel or edge**, for the target closest to one.

## Exposure time

All the targets share one exposure time. Choose how it is set with `--exposure`:

| Option | Exposure time |
|---|---|
| `brightest` | The one that suits the brightest target on the detector, so that none saturate. This is the default, unless the instrument's profile has a fixed exposure time |
| `most` | The one that gets the most targets to the signal-to-noise ratio (SNR) you give with `--snr`, even if brighter targets are lost |
| a number | That many seconds |

A much brighter target can hold the others back, as its exposures have to be short and each one adds read noise. For the stars in the picture, these are the two choices with an SNR of at least 400 in 10 minutes:

| Command | Exposure time | Targets that reach 400 |
|---|---|---|
| `--group m67.txt --absolute --snr 400` | 0.61 s | 7 of 10 |
| `--group m67.txt --absolute --snr 400 --exposure most` | 2.02 s | 8 of 10, without the brightest |

Whichever you choose, fieldplacer shows every exposure time worth considering, and what it would mean for the targets wherever they are on the detector:

```
--- Exposure Times (SNR in 10 min) ---
 Time (s)  Suits target         Too bright  Lowest SNR  Highest SNR     Reach 400
    0.608  604917629355042176            0         245         4629             7
     2.02  604917728138508160            1         457         4555             9
     4.52  604917831219174528            2         663         4140             8
```

The SNR is for the target alone, over the time set by `exposure.bin_minutes` in the [instrument's profile](instruments.md). `--snr` has no default, as what is good enough depends on what you are observing.

Exposure times need the `mphot` [precision model](precision.md). With `ranking`, only the positions of the stars matter.

## Dithering

Moving the telescope between exposures, so that each star falls on different pixels, averages over errors in the flat field and lets you measure the sky from the images themselves. Give the number of positions with `--dither`:

```bash
fieldplacer --group m67.txt --absolute --dither 5 --save --viz
```

Fieldplacer makes a pattern, then finds the best place for all of it at once. The [rules above](#how-the-pointing-is-chosen) then count each target at each position, so a target that is clean at four of five positions counts as four.

![The SPIRIT detector, with ten stars in M67 at each of five positions. Eight are clean at every position, and two are off the edge. A closer look at one star shows its five apertures, numbered in order, with none in the same row or column.](images/dither.png)

It shows where to point the detector center at each position, how far that is from the first, the pixel that the first target falls on, and how many targets are clean:

| | RA (deg) | Dec (deg) | East (arcsec) | North (arcsec) | X | Y | Clean |
|---|---|---|---|---|---|---|---|
| 1 | 132.808995 | 11.814807 | 0.0 | 0.0 | 104.4 | 810.9 | 8 |
| 2 | 132.810148 | 11.813702 | 4.1 | -4.0 | 117.4 | 797.9 | 8 |
| 3 | 132.811239 | 11.818176 | 7.9 | 12.1 | 130.4 | 849.9 | 8 |
| 4 | 132.812405 | 11.815955 | 12.0 | 4.1 | 143.4 | 823.9 | 8 |
| 5 | 132.813533 | 11.817081 | 16.0 | 8.2 | 156.4 | 836.9 | 8 |

**The pattern** is irregular on purpose. No two positions share a row or column of the detector, in case a whole one is bad, and no two steps are the same, so that every pair of positions compares different pixels. This is a [Costas array](https://en.wikipedia.org/wiki/Costas_array). [Arendt et al. (2000)](https://arxiv.org/abs/astro-ph/0002258) explain why repeated steps make it harder to calibrate the detector.

**The step** is the smallest distance between two positions. By default, it is enough for a target's apertures not to share a row or column, and at least 4 times the width of stars (FWHM), so that each position shows the sky where a star was. Set it in arcseconds with `--dither-step`.

**The number of positions** is up to you. Five or nine are common. More of them average over more pixels, but take more time to move between and cover more of the detector, so targets near the edge are lost sooner.

Some things to consider:

- **Use it for absolute photometry or deep images.** It needs `--absolute`, as comparison stars are not chosen for a dither. For a time series, such as a transit, it is usually better to keep the stars on the same pixels.
- **The telescope's offsets need to be accurate.** Fieldplacer tells you how far each position can be out before a target touches a bad pixel or the edge.
- **Move before the sky changes.** In the near-infrared, this can be within minutes.
- **It does not choose fractions of a pixel**, which help if stars are less than about 2 pixels wide.

## What to bear in mind

- **The SNR does not include calibration.** For absolute photometry, errors in the zero point and flat field often matter more than the noise.
- **It is for one fixed pointing**, unless you use `--dither`.
- **A saturated target can spoil its neighbours.** Fieldplacer warns you about any on the detector.
- **Targets are never used as comparison stars** for each other.
