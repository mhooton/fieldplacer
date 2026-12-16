# Resuming a batch

Batch processing can be interrupted by network failures, connection drops, or other issues. The resume feature allows you to continue where you left off without reprocessing successful targets.

## How Resume Works

1. **Automatic State Tracking**: Each batch creates a `batch_metadata.json` file recording:
   - Bad pixel map used
   - Reference image
   - Critical parameters (aperture, grid spacing, edge padding, detector size)

2. **Consistency Validation**: When resuming, the code verifies that current parameters match the original batch. This prevents mixing results from different configurations.

3. **Progress Detection**: Reads `batch_summary_{YYYYMMDD}.csv` to identify:
   - `SUCCESS` targets (skip by default)
   - `FAILED` targets (retry by default)

4. **Appends Results**: New results are appended to the existing CSV, maintaining a complete record.

## Resume Examples

**Basic resume (retry failed targets):**
```bash
# Original batch started on Jan 20, interrupted
fieldplacer --batch targets.txt --optimize --save --viz

# Resume on Jan 21 or later
fieldplacer --batch targets.txt --resume 20250120 --optimize --save --viz
```

**Skip failed targets:**
```bash
# Don't retry targets that failed previously
fieldplacer --batch targets.txt --resume 20250120 --skip-failed --optimize
```

**Override configuration validation:**
```bash
# Force resume even if parameters changed (not recommended)
fieldplacer --batch targets.txt --resume 20250120 --force-config --optimize
```

## Resume Validation

The code validates that critical parameters match between original and resumed runs:
- Aperture radius
- Grid spacing
- Edge padding
- Detector dimensions
- Instrument settings and precision model

Batches from before December 2026 have precisions from an older model, so they cannot be resumed. Start a new batch instead.

**If parameters differ**, the code will error with a message like:
```
ERROR: Configuration mismatch detected:
  - Aperture radius: 8 vs 6
  - Grid spacing: 5 vs 3

Cannot resume batch with different parameters.
Use --force-config to override (not recommended).
```

**Why this matters:** Mixing results from different grid spacings or aperture sizes would make the batch summary CSV inconsistent and scientifically invalid.

## Bad Pixel Map Consistency

When resuming, the code **always uses the original bad pixel map** from the initial run, even if the settings file or `--bad-pixel-map` gives another. This ensures all targets in a batch use identical bad pixel maps.
