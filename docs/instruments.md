# Describe your instrument

Describe your instrument once, with `fieldplacer setup`. This saves a profile in `~/.fieldplacer/instruments/`, which you then use by name. Two are supplied: `spirit`, and `speculoos_Iz` (the SPECULOOS-South CCD cameras with the I+z filter).

```bash
# From an image taken with the instrument
fieldplacer setup mycamera --fits image.fits

# By hand
fieldplacer setup mycamera --manual

# Then
fieldplacer --instrument mycamera --target 1234567890 --optimize --save --viz
```

Both ways ask about anything missing or doubtful. For scripts, `--yes` asks nothing, and `--set NAME=VALUE` gives a setting (`--help` lists them all).

## From an image

| The image has | What happens |
|---|---|
| Everything in its header | The settings are shown for you to confirm |
| Keywords under other names or in other units | Common alternatives are recognised, including units given in a keyword's comment |
| No telescope size or altitude | They are filled in for Las Cumbres and ESO telescopes, or any site that astropy knows |
| No plate solution, or one that disagrees with the optics | It is plate-solved with Gaia, if the position and pixel scale are known |
| No seeing | It is measured from the stars, and used to suggest an aperture |
| No throughput calibration | The brightness of stars is compared with predictions, to correct a guessed throughput or reveal a wrong gain |

Use a dark-subtracted image with plenty of unsaturated stars, taken with the binning and windowing you will observe with. Some things are never in a header: give the bad pixel map with `--bad-pixel-map`.

Each value's origin is saved in the profile under `sources`, with any that nobody has confirmed.

Real headers from these are part of the tests:

| Source | Usually still missing for `mphot` |
|---|---|
| Las Cumbres 0.35 m, 0.4 m, 1 m and 2 m, raw and processed (BANZAI) | Obstruction (except 0.35 m), dark current. Raw 1 m images also have no gain |
| ESO: EFOSC2, FORS2, HAWK-I, OmegaCAM, SOFI, VIMOS, VIRCAM, WFI, SPECULOOS | Saturation level, dark current |
| CTIO DECam, CFHT MegaCam, Subaru HSC | Obstruction, and the exact filter curve |
| MaxIm DL, ACP, Astra and Voyager | Read noise, dark current and saturation level |

N.I.N.A. and INDI (KStars) headers are supported from their documentation, but have not been tested with real files. No header gives the throughput or the time between exposures.

Images from cameras with several chips need `--extension`, as each chip is a separate instrument to fieldplacer. Filters are not always what their names suggest: `R` and `r` are different filters, and `zs` is narrower than `z`. If fieldplacer does not know yours, give a CSV file, or its name in the [SVO Filter Profile Service](http://svo2.cab.inta-csic.es/theory/fps), e.g. `--set throughput.filter=Paranal/HAWKI.Ks`. Use a curve for the filter alone, as some there include the detector.

## Orientation

For manual entry, the rotation is the direction of the top of the image, from north through east: 0 if north is up, 90 if east is up. The image is mirrored if east is on the right when north is up.

Fieldplacer assumes that the detector always has the same orientation. If your mount turns the image by 180° at the meridian, say so when asked, and use `--rotate 180` for the other side. If your camera can be turned, `--rotate` gives any other angle.

## Throughput

Give the throughput of the mirrors, lenses and detector as the name of a supplied curve, a CSV file (wavelength in microns, fraction), or a single number. A single number is a poor approximation for filters that let through light beyond 1 micron, where CCD and CMOS detectors see little. The supplied curves are from mphot (MIT licence).

## Bad pixel maps

A bad pixel map is a FITS image of the same size as the detector, with 0 for good pixels and anything else for bad. Give its path, or just its name if it is in `~/.fieldplacer/bad_pixel_maps/`. These are used, in this order:

1. `--bad-pixel-map FILE`
2. `detector.bad_pixel_map_path` in the settings file (SPIRIT only)
3. `detector.bad_pixel_map` in the instrument's profile

Without one, every pixel is assumed to be good. Bad pixels change with time, so use a recent map. The SPIRIT map supplied here is an example, from December 2025.
