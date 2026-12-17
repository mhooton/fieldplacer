# How it works

1. **Queries Gaia** for the target star and potential comparison stars in the field
2. **Applies proper motion corrections** to propagate star positions to the current epoch
3. **Optimizes target placement** on the detector by:
   - Testing positions across the detector at configurable grid spacing using parallel processing
   - Filtering comparison stars by magnitude range and detector boundaries
   - Checking for bad pixel contamination in apertures
   - Leaving out comparison stars whose apertures overlap the target's, or each other's
   - Computing predicted precision with [mphot](https://github.com/ppp-one/mphot)
   - Selecting the position that maximizes precision while staying far from bad pixels and edges
4. **Warns about other stars** that put light in the target's aperture
5. **Generates visualizations and reports** showing optimal positioning strategy

## Position Optimization

1. **Query Expansion**: Queries Gaia for a field ~2× detector size to ensure all potential comparison stars are captured regardless of target placement

2. **Parallel Grid Search**: Tests target positions at regular intervals (`grid_spacing_pixels`) across the detector within valid bounds (accounting for `edge_padding_pixels` and `aperture.radius_pixels`)
   - Uses several CPU cores, and each tests different positions

3. **Position Validation**: For each tested position:
   - Checks target aperture for bad pixel contamination
   - Projects comparison stars to detector coordinates
   - Filters comparison stars by:
     - Magnitude range relative to target
     - Position on detector (fully within bounds)
     - Clean apertures (no bad pixels)
     - Apertures that do not overlap the target's, or that of a brighter comparison star
   - Calculates precision using mphot

4. **Selection**: Chooses position with:
   - Best (minimum) predicted precision
   - If tied (within 1%): maximum distance to nearest hazard (bad pixels or edges)

For several targets at once, every pointing that puts any of them on the detector is considered, and [they are ranked differently](groups.md#how-the-pointing-is-chosen).

## Pointing

To put the target on the optimal pixel, point the detector center at `detector_center_ra`, `detector_center_dec`. This works at any declination. The calculation assumes the detector keeps the same angle to north, wherever the telescope points, as in the instrument's profile.

`target_offset_ra_arcsec` is an angle on the sky. The difference in RA coordinate is larger by about 1/cos(Dec), and that approximation fails close to the poles, so use the detector center there. Within about a detector's width of a pole, some detector positions cannot be reached at all and are skipped.

## Speed

- **CPU cores**: 4 are used. Set the environment variable `N_CORES` to use another number
- **Grid spacing**: Smaller values (1-2 pixels) are more thorough but slower. Values of 3-5 pixels provide good balance
- **Detector size**: Processing time scales with detector area and grid density. Typical 1024×1280 detector with spacing=3 takes ~30-60 seconds per target on modern hardware
- **Batch processing**: Processes targets sequentially. Use batch mode for unattended overnight runs
- **Gaia queries**: The online archive can take from seconds to several minutes per target, mainly due to matching with 2MASS. A [local database](star_catalogue.md) avoids this
