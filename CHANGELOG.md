# Changelog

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
