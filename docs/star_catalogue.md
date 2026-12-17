# Star catalogue

Fieldplacer uses the online Gaia archive, unless you have a local database. The archive can be slow, and at times it fails. Fieldplacer then tries again, waiting longer each time.

For a few targets, the archive is all you need. For long target lists, a local database saves a lot of time.

With a local database, fieldplacer needs no network to choose positions, unless you give a name that it has not seen before. Set the environment variable `GAIADATABASEPATH` to where it is. `"use_local_db": false` in the [settings file](settings.md#settings-file) goes back to the archive. The database must be in SQLite, with one table for each degree of declination (named `-61_-60`, for example), and these columns:

| Column | Meaning |
|---|---|
| `source_id` | Gaia ID |
| `ra`, `dec`, `pmra`, `pmdec` | Position (degrees) and proper motion (mas/year) |
| `phot_g_mean_mag`, `g_rp`, `bp_rp` | Gaia G magnitude, and G−RP and BP−RP colours |
| `teff_gspphot` | Temperature (K) |
| `j_m` | 2MASS J magnitude |

The rest depends on the release of Gaia that it is from:

- **Gaia DR4** needs two more tables. `catalogue_info` has the columns `gaia_release` (`DR4`) and `ref_epoch`, the epoch of the positions. `older_ids` lists the stars whose ID changed, with the columns `release` (2 or 3), `old_id` and `source_id`. It should also list any old ID whose star is not in the database, if its number is now another star's ID. Leave `source_id` empty for these, or fieldplacer will use the other star.
- **Gaia DR3** needs a column `dr2_source_id`, for the stars' DR2 IDs. If two stars have the same one, fieldplacer uses the star that kept the ID, or else the brighter one, and warns you. A database with no `catalogue_info` is taken to be from DR3, with positions for 2016.0.

Add an index to each table for `ra`, and for each column of IDs. Without them, finding a target can take a minute rather than a few milliseconds.

## Gaia IDs

About 1 star in 25 changed its ID between Gaia DR3 and DR4, and some old IDs now belong to a different star. So fieldplacer needs to know which release an ID is from. A number alone is a **DR2** ID. For the others, write the release first:

```bash
fieldplacer --target 2635476908753563008 --optimize
fieldplacer --target Gaia DR3 4393265392168829056 --optimize
```

This works on the command line, in lists of targets and in [your own names](names.md#your-own-names). `Gaia EDR3` means the same as `Gaia DR3`. Which IDs you can use depends on the catalogue:

| Catalogue | IDs |
|---|---|
| Gaia DR4 database | DR2, DR3 and DR4 |
| Gaia DR3 database | DR2 and DR3 |
| Online archive | DR2, and DR3 for stars that are also in DR2 |

[Results](outputs.md) give your ID for the target and its release. The IDs of other stars are from the catalogue that was used, which the results name.
