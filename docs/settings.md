# Files and settings

## Where files go

| Where | What |
|---|---|
| `fieldplacer_runs/` in the current folder | Results. To put them somewhere else, set `runs_dir` in the [settings file](settings.md#settings-file), or the environment variable `FIELDPLACER_RUNS_DIR` |
| `~/.fieldplacer/instruments/` | Instruments you have described |
| `~/.fieldplacer/bad_pixel_maps/` | Bad pixel maps you can give by name |
| `~/.fieldplacer/names.csv` | [Names of targets](names.md#your-own-names) that you have used or added |
| `~/.fieldplacer/config.json` | [Settings](settings.md#settings-file), if you want to change any |

`~/.fieldplacer` also has files that fieldplacer downloads or makes for itself. To use another folder, set the environment variable `FIELDPLACER_HOME`.

## Settings file

You do not need one. To change settings for every run, make `~/.fieldplacer/config.json`, or give another file with `--config`:

| Setting | Meaning |
|---|---|
| `instrument` | Instrument to use if you do not give `--instrument` |
| `runs_dir` | Where results go |
| `use_local_db` | `true` or `false` to insist on the local star catalogue or the online one |
| `teff_fallback` | Temperature (K) for targets that have none in Gaia |

If the instrument is SPIRIT, any setting from its profile can be changed here too, for example:

```json
{
  "aperture": {
    "radius_pixels": 6
  },
  "comparison_star_limits": {
    "fainter_limit": 4.2,
    "brighter_limit": -0.6
  },
  "conditions": {
    "seeing_arcsec": 1.35
  }
}
```

`reference_image` gives the path of a plate-solved image to take SPIRIT's size and orientation from, and `detector.bad_pixel_map_path` its bad pixel map.

For other instruments, change the profile itself, or make another with `fieldplacer setup`.
