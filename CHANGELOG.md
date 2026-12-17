# Changelog

## 0.3.0

Not released yet.

- Can use a local database from Gaia DR4, as well as DR3. Results say which catalogue was used.
- Takes Gaia DR3 and DR4 IDs, such as `Gaia DR3 3864972938605115520`. A number alone is still a DR2 ID.
  DR4 IDs need a local DR4 database.
- With a local database, stars that are not in DR2 can be targets, such as Wolf 359.
- Results give the Gaia release of each target's ID, as `gaia_release`.
- `names.csv` has a column `gaia_id` in place of `gaia_dr2_id`. Files from 0.2.0 still work.
- If two stars in a DR3 database have the same DR2 ID, the one that kept the ID is used, or else the brighter one, with a
  warning. Before, it was the first one found, which was sometimes a faint neighbour.
- `--target` gives a short message if the star is not found, as `--group` does.
- `fieldplacer name TIC 441420236` looks up that star. Before, it saved the number as the Gaia ID of a star called TIC.

## 0.2.0

Released on 17 December 2026.

- Takes the names of stars and planets, as well as Gaia DR2 IDs. Results and pictures are labelled
  with the names you give. `fieldplacer name` shows which star a name means, or saves one of your own.
- Target lists can have a name or Gaia ID on each line. In a table, targets with no `GAIA_ID` are now
  found by their name, rather than left out.
- A batch only processes each star once, even if it is in the list twice.
- Finds the best pointing for several targets at once, with `--group`. With `--absolute`, it does
  not need comparison stars.
- The targets in a group share an exposure time. It can suit the brightest, be fixed, or get the
  most targets to a signal-to-noise ratio that you choose.
- Plans a dither with `--dither`, for absolute photometry. It finds the best place for every position
  of the pattern at once, and shows how to move the telescope between them.
- Warns if a target at the detector centre would have bad pixels in its aperture.

## 0.1.0

Released on 17 December 2026.

The first release, and the first under the name fieldplacer. Until now it was called
goibniu and run from a copy of the repository.

- Installs with `pip install fieldplacer`, and everything is run with one command, `fieldplacer`.
- Works with any imaging instrument. `fieldplacer setup` describes yours, from one of its
  images or by hand.
- Predicts the precision with mphot.
- Never uses comparison stars whose apertures overlap the target's or each other's, and warns
  about other stars in the target's aperture.

For anyone who used it as goibniu:

- `python src/predict_target_precision.py` is now `fieldplacer`, with the same options, except
  that `--download-bpm` is gone. Use `--bad-pixel-map FILE` instead.
- The decision tree for SPIRIT is gone, with the `target_zyj` column. `combined_mag` is now a
  J magnitude for SPIRIT.
- Results go in `fieldplacer_runs/` in the current folder, unless you set
  `FIELDPLACER_RUNS_DIR`.
- `configs/config.json` is now `~/.fieldplacer/config.json`, and is not needed for SPIRIT.
