# Predicted precision

## Precision models

| Model | Needs | Gives |
|---|---|---|
| `mphot` | Telescope, camera and throughput | Precision, exposure time and sources of noise |
| `ranking` | Only the detector, band and aperture | The position with the brightest comparison stars, but no precision |

`mphot` calculates the noise of the target and of each comparison star, and leaves out comparison stars that would saturate. `mphot` and `ranking` treat positions within 1% (or 0.01 mag) of the best as equally good, and choose the one furthest from bad pixels and edges.

mphot calculates the photon noise, scintillation, sky, dark current and read noise of the target and of each comparison star, which are then combined.

## Using the predicted precision

Fieldplacer does not decide whether a precision is good enough. That depends on what you are observing, so judge it yourself, and compare some predictions with your own light curves.

**Trust comparisons more than absolute values:**

- **One position with another** is the most reliable comparison, as it is the same star on the same night with different comparison stars.
- **One field with another** is reliable if the predictions differ clearly. Conditions change from night to night, so small differences mean little.
- **The precision itself** depends on how well the profile matches your instrument. Expect real noise to be higher than predicted.

The comparisons hardly depend on the details of the instrument. In predictions for 45 fields, halving or doubling the throughput or read noise changed the precision by up to 40%, but the position chosen was never more than 3% worse than the best one. So a profile with approximate values is still useful for choosing positions and fields.

Absolute values need a profile that matches your instrument. They also leave out slow trends from the atmosphere, the detector and the star itself. To check them, compare with real light curves (`tools/check_noise_model.py` does this for SPECULOOS pipeline files), and adjust `throughput.scale` if stars are fainter than predicted. `fieldplacer setup` offers to do this from an image.

## Other stars in the target's aperture

Fieldplacer warns you about any star that adds at least 1% to the light in the target's aperture. Moving the target on the detector does not help, but you may want a smaller aperture or better seeing, and such a star makes transits look shallower. Its light is not included in the predicted precision.

The fraction is an estimate. It compares the stars in the Gaia G band, not in your filter, and assumes the typical seeing in the instrument's profile. Pairs too close for Gaia to separate are not found.
