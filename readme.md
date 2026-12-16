# fieldplacer

![Goibniu, the smith god of Irish myth, at his anvil](https://raw.githubusercontent.com/mhooton/fieldplacer/main/goibniu.png)

Fieldplacer finds the best place on your detector for a target and its comparison stars, for precise differential photometry.

It was called goibniu until December 2026, after the smith god in the picture.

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

Then find the best position for a target, from its Gaia DR2 ID:

```bash
fieldplacer --instrument mycamera --target 2635476908753563008 --optimize --save --viz
```

This prints where to point the telescope, and puts the results in `fieldplacer_runs/` in the current folder. The [examples](https://github.com/mhooton/fieldplacer/tree/main/examples) have the results for this target with SPIRIT, the camera that fieldplacer was written for. SPIRIT is used if you do not give `--instrument`.

![A sky survey image of the field, with the target, its comparison stars and the best position of the detector drawn on it](https://raw.githubusercontent.com/mhooton/fieldplacer/main/docs/images/example.jpg)

## What It Does

1. **Queries Gaia** for the target star and potential comparison stars in the field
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
