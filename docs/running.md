# Running it

## Single Target Mode

```bash
# Basic optimization
fieldplacer --target 1234567890 --optimize

# With all outputs
fieldplacer --target 1234567890 --optimize --save --viz --map

# Centered prediction (non-optimized), using the same comparison star selection as the optimizer
fieldplacer --target 1234567890 --centered
```

## Batch Processing Mode

```bash
# Process multiple targets from a list
fieldplacer --batch targets.txt --optimize --save --viz --map

# Resume an interrupted batch from a specific date
fieldplacer --batch targets.txt --resume 20250120 --optimize --save --viz

# Resume and skip failed targets (don't retry them)
fieldplacer --batch targets.txt --resume 20250120 --skip-failed --optimize
```

**Target list format** (space or comma-separated, Gaia ID in 3rd column):
```
Sp0000-1245  00002867-1245153 2421137424841635840  0.1193751 -12.7542112 ...
Sp0000-0533  00003477-0533070 2443091236074493824  0.1449558  -5.5520516 ...
```

## Command-Line Arguments

**Target Selection (required, mutually exclusive):**
- `--target GAIA_ID` - Process single target by Gaia DR2 source ID
- `--batch FILE` - Process multiple targets from a file

**Operation Modes:**
- `--optimize` - Run position optimization (recommended)
- `--centered` - Run centered prediction without optimization
- `--save` - Save results to JSON file
- `--viz` - Create sky survey visualization with optimal positioning
- `--map` - Create precision map showing precision across detector

**Batch Resume Options:**
- `--resume YYYYMMDD` - Resume batch from specified date (e.g., `--resume 20250120`)
- `--skip-failed` - Skip retrying failed targets when resuming (default: retry failed targets)
- `--force-config` - Override configuration validation errors when resuming (not recommended)

**Instrument:**
- `--instrument NAME` - Use an instrument you have described, or a supplied one (or a path to its JSON file). Default: SPIRIT
- `--precision {mphot,ranking}` - Use a different precision model from the profile's
- `--bad-pixel-map FILE` - Use this bad pixel map instead of the instrument's
- `--rotate DEGREES` - Turn the detector from its usual orientation, from north through east
