# Troubleshooting

## "No comparison stars found in magnitude range"

- Target may be isolated or in sparse field
- Change `comparison_star_limits` in the instrument's profile, to widen the magnitude range

## "The mphot precision model needs the mphot package"

- `pip install mphot`

## "Measuring an image needs photutils and twirl"

- `pip install "fieldplacer[image]"`

## "No valid positions found"

- Detector may be too contaminated with bad pixels
- Try reducing `aperture.radius_pixels` or `edge_padding_pixels`
- Check that bad pixel map is correct

## "The targets are spread over ..."

- `--group` finds one pointing, so the targets must be close together. Split them into smaller groups, or use `--batch` to observe each separately

## "A dither of ... positions ... does not fit on the detector"

- Use fewer positions, or a smaller `--dither-step`

## "There are bad pixels in the target's aperture at the detector centre"

- This is a warning from a centered prediction. Use `--optimize` to find a better position

## "Bad pixel map ... but the detector is ..."

- The map is for a different instrument, or for images with different binning or windowing

## "None of the stars found in the image could be matched"

- Check that the header's position and pixel scale are right, or give them with `--position` and `--set detector.pixel_scale_arcsec=`
- Use a dark-subtracted image, as hot pixels can be mistaken for stars

## "Stars in the image are ... times as bright as predicted"

- The usual cause is a `GAIN` that is not in electrons per ADU. The read noise and dark current are then often wrong by the same factor

## "... is more than one star. Choose one of: ..."

- The name is for a pair or a system. Use the name or Gaia ID of one of the stars listed

## "... was not found in SIMBAD"

- Check how the name is written, with `fieldplacer name`, or give its Gaia ID. See [](names.md)

## "SIMBAD and its mirrors are not answering"

- Names you have used before still work, and so do Gaia IDs. Otherwise, try again later

## "... has no match in Gaia DR2"

- The online archive is searched by DR2 ID, and DR2 did not have this star. It may have seen it as one star with a close neighbour. Use a [local database](star_catalogue.md)
- Check that the ID is from DR3. Some stars have a different ID in DR2

## "Target star not found in query results"

- The Gaia ID may be incorrect, or from another release. A number alone is a DR2 ID. See [](star_catalogue.md#gaia-ids)
- Target may not have 2MASS crossmatch (required for J-band magnitude)

## "The local Gaia database was not found"

- `GAIADATABASEPATH` is set, or `use_local_db` is true, but there is no file there. Correct it, or set `use_local_db` to false

## "Gaia archive returned transient error"

- The archive is having problems. Fieldplacer tries again by itself, but you may need to wait, or use a [local database](star_catalogue.md)

## Visualization shows wrong orientation

- Survey image orientation may differ from detector
- This is cosmetic only; optimal positioning calculations are correct

## "Batch metadata not found" when resuming

- The batch directory may be from an older version before metadata was saved
- Cannot safely resume - start a new batch

## "Configuration mismatch detected" when resuming

- Current config differs from original batch parameters
- Either restore original config or use `--force-config` (not recommended)
- Mixing different parameters in one batch invalidates scientific consistency

## Resume completed but some targets still FAILED

- Transient failures (network issues) may succeed on retry
- Persistent failures (no comparison stars, bad Gaia ID) will fail again
- Check `error_message` column in CSV for details
- Use `--skip-failed` on subsequent resumes to stop retrying persistent failures
