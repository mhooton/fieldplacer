<img src="https://raw.githubusercontent.com/mhooton/fieldplacer/main/docs/images/logo.png" align="right" width="170" alt="The fieldplacer logo: a detector moved from a dashed outline to take in three comparison stars beside the target">

# fieldplacer

[![PyPI](https://img.shields.io/pypi/v/fieldplacer)](https://pypi.org/project/fieldplacer/)
[![Tests](https://github.com/mhooton/fieldplacer/actions/workflows/tests.yml/badge.svg)](https://github.com/mhooton/fieldplacer/actions/workflows/tests.yml)
[![Documentation](https://readthedocs.org/projects/fieldplacer/badge/?version=latest)](https://fieldplacer.readthedocs.io)

Fieldplacer finds the best place on your detector for a target and its comparison stars, for precise differential photometry. It can also place several targets at once, with or without comparison stars, and plan a dither. It works with any imaging instrument.

Until December 2026 it was called goibniu.

![Left: the stars around TRAPPIST-1, with two outlines of the detector. With the target in the centre, it misses a bright star that the best position takes in. Right: a map of the predicted noise for each position of the target, which is 0.59 parts per thousand in the centre and 0.41 in the best position.](https://raw.githubusercontent.com/mhooton/fieldplacer/main/docs/images/front.png)

*TRAPPIST-1 with the SPIRIT camera. Moving the target away from the centre takes in a bright comparison star, and cuts the predicted noise by about 30%.*

## Quick Start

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

Or for several targets in one field, without comparison stars:

```bash
fieldplacer --instrument mycamera --group "GJ 3473" "LP 544-12" --absolute --save --viz
```

Both print where to point the telescope, and put the results in `fieldplacer_runs/` in the current folder. The [examples](https://github.com/mhooton/fieldplacer/tree/main/examples) have results for single targets and a group with SPIRIT, the camera that fieldplacer was written for. SPIRIT is used if you do not give `--instrument`.

## What It Does

1. **Finds the target in Gaia**, from any name that SIMBAD or the NASA Exoplanet Archive knows, and potential comparison stars in the field
2. **Applies proper motion corrections** to propagate star positions to the current epoch
3. **Optimizes target placement** on the detector by:
   - Testing positions across the detector at configurable grid spacing using parallel processing
   - Filtering comparison stars by magnitude range and detector boundaries
   - Checking for bad pixel contamination in apertures
   - Leaving out comparison stars whose apertures overlap the target's, or each other's
   - Computing predicted precision with [mphot](https://github.com/ppp-one/mphot)
   - Selecting the position that maximizes precision while staying far from bad pixels and edges
4. **Warns about other stars** that put light in the target's aperture
5. **Generates visualizations and reports** showing optimal positioning strategy

## Documentation

The full documentation is at [fieldplacer.readthedocs.io](https://fieldplacer.readthedocs.io):

- [Describe your instrument](https://fieldplacer.readthedocs.io/en/latest/instruments.html), from one of its images or by hand
- [Naming targets](https://fieldplacer.readthedocs.io/en/latest/names.html), and adding your own names
- [Several targets at once](https://fieldplacer.readthedocs.io/en/latest/groups.html), their exposure time and dithering
- [Predicted precision](https://fieldplacer.readthedocs.io/en/latest/precision.html), and how far to trust it
- [Running it](https://fieldplacer.readthedocs.io/en/latest/running.html), for one target or many
- [Star catalogue](https://fieldplacer.readthedocs.io/en/latest/star_catalogue.html), online or on your own computer
- [Troubleshooting](https://fieldplacer.readthedocs.io/en/latest/troubleshooting.html)

## Development

```bash
git clone https://github.com/mhooton/fieldplacer
cd fieldplacer
pip install -e ".[image]"
python -m unittest discover tests
```

The tests take a few minutes, and need no network or star catalogue. `tools/check_noise_model.py` compares mphot's predictions with real light curves.

To release a version, change `__version__` in `src/fieldplacer/__init__.py`, then publish a GitHub release with the tag `v` and that number. It is uploaded to PyPI automatically.

## Citation

If you use this tool in published research, please cite:
- Gaia DR2 catalog (Gaia Collaboration et al. 2018)
- 2MASS catalog (Skrutskie et al. 2006)
- mphot (Pedersen et al. 2024), if you used the `mphot` model
- SPECULOOS project (Delrez et al. 2018)

## Licence

BSD 3-clause (see `LICENSE`). The supplied throughput curves come from mphot, and are under its MIT licence.
