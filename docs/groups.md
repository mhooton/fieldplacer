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

## What to bear in mind

- **The SNR does not include calibration.** For absolute photometry, errors in the zero point and flat field often matter more than the noise.
- **It is for one fixed pointing.** If you move the telescope between exposures (dithering), each target only spends some of its time on any bad pixel, so the exact pointing matters less.
- **A saturated target can spoil its neighbours.** Fieldplacer warns you about any on the detector.
- **Targets are never used as comparison stars** for each other.
