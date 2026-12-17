# Running it

## Single Target Mode

```bash
# Basic optimization, by name or Gaia ID
fieldplacer --target TRAPPIST-1 --optimize
fieldplacer --target 2635476908753563008 --optimize

# With all outputs
fieldplacer --target TRAPPIST-1 --optimize --save --viz --map

# Centered prediction (non-optimized), using the same comparison star selection as the optimizer
fieldplacer --target TRAPPIST-1 --centered
```

## Several Targets in One Field

```bash
# Differential photometry of every target in a list
fieldplacer --group cluster.txt --save --viz

# Absolute photometry, with the exposure time that gets the most targets to an SNR of 400
fieldplacer --group cluster.txt --absolute --exposure most --snr 400 --save --viz

# The same, moving the telescope between 5 positions
fieldplacer --group cluster.txt --absolute --exposure most --snr 400 --dither 5 --save --viz
```

See [](groups.md).

## Batch Processing Mode

```bash
# Process multiple targets from a list
fieldplacer --batch targets.txt --optimize --save --viz --map

# Resume an interrupted batch from a specific date
fieldplacer --batch targets.txt --resume 20250120 --optimize --save --viz

# Resume and skip failed targets (don't retry them)
fieldplacer --batch targets.txt --resume 20250120 --skip-failed --optimize
```

### Lists of targets

`--batch` and `--group` read the same files, in any of three formats:

1. A [name](names.md) or [Gaia ID](star_catalogue.md#gaia-ids) on each line:
   ```
   TRAPPIST-1
   GJ 1214
   4886243456388510720
   ```
2. Columns separated by spaces or commas, with the Gaia DR2 ID in the third:
   ```
   Sp0000-1245  00002867-1245153 2421137424841635840  0.1193751 -12.7542112 ...
   Sp0000-0533  00003477-0533070 2443091236074493824  0.1449558  -5.5520516 ...
   ```
3. A table with `|` between its columns. IDs are in a column called `GAIA_ID`, and any target without one is found by its name in `NAME` or `OBJECT`:
   ```
   | OBJECT     | GAIA_ID             |
   |------------|---------------------|
   | TRAPPIST-1 | 2635476908753563008 |
   | GJ 1214    |                     |
   ```

Lines that start with `#` are ignored.

## Command-Line Arguments

**Target Selection (required, mutually exclusive):**
- `--target NAME` - Process single target, by [name](names.md) or [Gaia ID](star_catalogue.md#gaia-ids)
- `--group NAME [NAME ...]` or `--group FILE` - Find the best pointing for several targets together
- `--batch FILE` - Process multiple targets from a file, each with its own position

**Operation Modes:**
- `--optimize` - Run position optimization (recommended)
- `--centered` - Run centered prediction without optimization
- `--save` - Save results to JSON file
- `--viz` - Create sky survey visualization with optimal positioning
- `--map` - Create precision map showing precision across detector

**Group Options:**
- `--absolute` - Absolute photometry, without comparison stars
- `--exposure {brightest,most,SECONDS}` - How to set the exposure time that the targets share
- `--snr SNR` - Only count targets that reach this signal-to-noise ratio
- `--dither N` - Move the telescope between this many positions. Needs `--absolute`
- `--dither-step ARCSEC` - Smallest distance between two of them

`--optimize` is not needed with `--group`. `--centered` and `--map` do not work with it.

**Batch Resume Options:**
- `--resume YYYYMMDD` - Resume batch from specified date (e.g., `--resume 20250120`)
- `--skip-failed` - Skip retrying failed targets when resuming (default: retry failed targets)
- `--force-config` - Override configuration validation errors when resuming (not recommended)

**Instrument:**
- `--instrument NAME` - Use an instrument you have described, or a supplied one (or a path to its JSON file). Default: SPIRIT
- `--precision {mphot,ranking}` - Use a different precision model from the profile's
- `--bad-pixel-map FILE` - Use this bad pixel map instead of the instrument's
- `--rotate DEGREES` - Turn the detector from its usual orientation, from north through east
