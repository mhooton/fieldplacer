# Naming targets

Give a target by any name that it is known by, or by its [Gaia ID](star_catalogue.md#gaia-ids):

```bash
fieldplacer --target TRAPPIST-1 --optimize
fieldplacer --target TOI-700 d --optimize
fieldplacer --target 2635476908753563008 --optimize
```

Names work in [groups](groups.md) and [lists](running.md#lists-of-targets) too. With `--group`, put quotes around names that have spaces.

Fieldplacer looks the name up in [SIMBAD](https://simbad.cds.unistra.fr/simbad/), then in the [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu) if SIMBAD does not know it. It then shows which star it found, so check that this is the one you meant:

```
TOI-700 d: Gaia DR2 5284517766615492736, G=12.1 (TOI-700 in SIMBAD)
```

To only look up a name, use `fieldplacer name`:

```bash
fieldplacer name GJ 1214
```

## What works

- **Stars**, by most names and catalogue numbers, such as GJ, HD, LP, TIC, TOI, K2 or 2MASS. Capitals and spaces rarely matter.
- **Planets**, which give the star that they orbit. A small letter at the end is a planet, and a capital is a star: GJ 86 b orbits GJ 86, and GJ 86 B is its companion.

Some names need more from you:

- **Pairs of stars**, such as Luhman 16. Fieldplacer stops and lists the stars in it, with their IDs, for you to choose one.
- **Stars that Gaia does not have**, such as Vega, which is too bright. Fieldplacer cannot use these as targets.
- **Stars that are in Gaia DR3 but not DR2**, such as Wolf 359. These need a [local database](star_catalogue.md), as fieldplacer searches the online archive by DR2 ID.

A name is never matched by its position alone. Nearby stars move, so an old position can be minutes of arc from where the star is now.

## Your own names

To use a name that only you know, save it with its Gaia ID:

```bash
fieldplacer name "my star" 2635476908753563008
fieldplacer name "my other star" Gaia DR3 3864972938605115520
```

A number alone is a DR2 ID, and needs at least 12 digits here, as other catalogues have shorter ones. For the few Gaia IDs that are shorter, write `Gaia DR2` first.

This goes in `names.csv` in `~/.fieldplacer`, which you can also edit. It needs only the columns `name` and `gaia_id`, and the last line for each name is used. Do not save it from a spreadsheet program, as most of them round long numbers such as Gaia IDs.

Every name that is looked up is saved there too, so it is only looked up once. If one is wrong, save it again with the right ID.

## If SIMBAD is down

Fieldplacer tries SIMBAD's mirrors in South Africa and at Harvard, then the NASA Exoplanet Archive. Names that are already saved, and Gaia IDs, do not need any of them.

The names that you look up are sent to these services. To keep one private, save it as your own name, or use its ID.
