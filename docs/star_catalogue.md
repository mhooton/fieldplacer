# Star catalogue

Fieldplacer uses the online Gaia archive, unless you have a local database. The archive can be slow, and at times it fails. Fieldplacer then tries again, waiting longer each time.

For a few targets, the archive is all you need. For long target lists, a local database saves a lot of time.

With a local database, fieldplacer needs no network to choose positions, unless you give a name that it has not seen before. Set the environment variable `GAIADATABASEPATH` to where it is. `"use_local_db": false` in the [settings file](settings.md#settings-file) goes back to the archive. The database must be in SQLite, with one table for each degree of declination (named `-61_-60`, for example), and these columns:

| Column | Meaning |
|---|---|
| `source_id`, `dr2_source_id` | Gaia DR3 and DR2 IDs. Targets are looked up by their DR2 ID |
| `ra`, `dec`, `pmra`, `pmdec` | Position at epoch 2016.0 (degrees) and proper motion (mas/year) |
| `phot_g_mean_mag`, `g_rp`, `bp_rp` | Gaia G magnitude, and G−RP and BP−RP colours |
| `teff_gspphot` | Temperature (K) |
| `j_m` | 2MASS J magnitude |

Targets are found by their Gaia DR2 ID, which fieldplacer looks up if you give a [name](names.md). Some stars have a different ID in DR3 or DR4.
