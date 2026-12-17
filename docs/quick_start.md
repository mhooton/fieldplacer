# Quick start

You need Python 3.11 or later, on macOS or Linux.

```bash
pip install fieldplacer
```

Describe your camera once, from one of its images. This needs two more packages, which the `[image]` option adds:

```bash
pip install "fieldplacer[image]"
fieldplacer setup mycamera --fits image.fits
```

Then find the best position for a target, from its name or Gaia DR2 ID:

```bash
fieldplacer --instrument mycamera --target TRAPPIST-1 --optimize --save --viz
```

This prints where to point the telescope, and puts the results in `fieldplacer_runs/` in the current folder. The [examples](https://github.com/mhooton/fieldplacer/tree/main/examples) have the results for this target with SPIRIT, the camera that fieldplacer was written for. SPIRIT is used if you do not give `--instrument`.

![A sky survey image of the field, with the target, its comparison stars and the best position of the detector drawn on it](images/example.jpg)

The plot from `--viz` shows the detector (green dashes) in its best position, with the target (red) and the stars it could be compared with (blue).

To try it without describing a camera, leave out `--instrument mycamera`. This uses SPIRIT.

Next:

- [Describe your instrument](instruments.md) goes through what a good image needs, and what is never in a header.
- [Naming targets](names.md) says which names work, and how to add your own.
- [Predicted precision](precision.md) says how far to trust the numbers.
- [Star catalogue](star_catalogue.md) helps if the online Gaia archive is slow.
