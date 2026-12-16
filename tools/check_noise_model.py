"""
Compare the precision that mphot predicts with the scatter measured in real light curves.

    python tools/check_noise_model.py --instrument spirit FILE [FILE ...]

Each FILE is a night's output from the SPECULOOS pipeline (*_output.fits), which holds the light
curves of every star in the field. The exposure time, airmass and seeing are taken from the file,
and everything else from the instrument profile. Each star is divided by the ten others with the
lowest predicted noise, with no correction for systematic errors.

Two measurements are compared with the prediction, both for the profile's time bin:

in-bin   scatter between exposures within each bin, divided by the square root of their number.
         This is the random noise that mphot predicts.
binned   scatter of the binned light curve. This also includes slow systematic errors, which
         mphot does not predict.

For SPIRIT, the decision tree's prediction for the target is also shown.
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))

from config import load_config
from coordinate_utils import sky_to_offset
from gaia_queries import get_bright_stars
from noise_model import MphotNoise, ensemble_noise
from precision_prediction import combined_mag, convert_j_to_zyj, prediction_from_DT
from setup_instrument import use_local_database

APERTURE = 'FLUX_5'  # twice the core radius, which loses little light
N_COMPARISON = 10
# Stars are chosen by how full their brightest pixel should be, not only by how full it was. Otherwise the
# brightest stars used would be the ones that were faint or blurred because of bad conditions.
LARGEST_FILL = 0.6


def typical(table, name, default=None):
    """Median of the positive values in a column of the image list."""
    values = np.asarray(table[name], dtype=float)
    values = values[np.isfinite(values) & (values > 0)]
    return float(np.median(values)) if len(values) else default


def catalogue_magnitudes(catalogue, band):
    """Look up the magnitudes and temperatures of stars by Gaia ID. Missing values are NaN."""
    ra, dec = np.asarray(catalogue['RA'], dtype=float), np.asarray(catalogue['DEC'], dtype=float)
    centre = float(np.median(ra)), float(np.median(dec))
    half_size = max(np.ptp(offset) for offset in sky_to_offset(ra, dec, *centre)) / 2 + 0.05
    stars = get_bright_stars(*centre, half_size, half_size, band, 5000, 2016.0, use_local_database())
    values = {str(star): (float(np.ma.filled(mag, np.nan)), float(np.ma.filled(teff, np.nan)))
              for star, mag, teff in zip(stars['source_id'], stars['mag'], stars['teff_val'])}
    mags, teffs = np.full(len(catalogue), np.nan), np.full(len(catalogue), np.nan)
    for column in ('GAIA_DR2_ID', 'GAIA_DR3_ID'):  # the online archive gives DR2 IDs, and the local database DR3
        if column in catalogue.names:
            for k, star in enumerate(catalogue[column]):
                if str(star).strip() in values:
                    mags[k], teffs[k] = values[str(star).strip()]
    return mags, teffs


def measure_scatter(light_curve, per_bin):
    """Get the in-bin and binned scatter of a light curve, as fractions."""
    light_curve = light_curve / np.nanmedian(light_curve)
    deviation = np.abs(light_curve - 1)
    light_curve = np.where(deviation < 6 * 1.4826 * np.nanmedian(deviation), light_curve, np.nan)
    bins = light_curve[:len(light_curve) // per_bin * per_bin].reshape(-1, per_bin)
    in_bin = np.nanmedian(np.nanstd(bins, axis=1, ddof=1)) / np.sqrt(per_bin)
    return in_bin, np.nanstd(np.nanmean(bins, axis=1), ddof=1)


def check_night(path, config, gain):
    """
    Compare prediction and measurement for every usable star in a file.

    Returns:
        DataFrame with one row per star. Precisions are in parts per thousand.
    """
    with fits.open(path) as hdus:
        images, catalogue = hdus['IMAGELIST'].data, hdus['CATALOGUE'].data
        flux = hdus[APERTURE].data.astype(float)
        peak = np.nanpercentile(hdus['PEAK'].data, 95, axis=1)
        time = np.nanmedian(hdus['JD'].data, axis=0)
        header = hdus[0].header
        target_id = str(header.get('GAIA_DR2_ID', header.get('GAIA_ID', '')))
        target_teff = header.get('TEFF')

    exposure = typical(images, 'EXPTIME' if 'EXPTIME' in images.names else 'EXPOSURE')
    cadence = float(np.median(np.diff(time))) * 86400
    config['exposure']['time_s'] = exposure
    config['camera']['readout_time_s'] = max(cadence - exposure, 0)
    config['conditions']['airmass'] = typical(images, 'AIRMASS')
    config['conditions']['seeing_arcsec'] = typical(images, 'SEEING', config['conditions']['seeing_arcsec'])
    config['aperture']['radius_pixels'] = 2 * typical(images, 'RCORE')
    gain = gain or typical(images, 'GAIN')
    model = MphotNoise(config)

    mags, teffs = catalogue_magnitudes(catalogue, config['band'])
    is_target = np.array([str(star).strip() == target_id for star in catalogue['GAIA_DR2_ID']])
    if isinstance(target_teff, (int, float)):
        teffs[is_target] = target_teff
    # The pipeline can list a bright star more than once, with the extra entries in its halo
    brightest = {}
    for star in np.argsort(np.nan_to_num(np.nanmedian(flux, axis=1))):
        brightest[str(catalogue['GAIA_DR2_ID'][star]).strip()] = star
    first = np.isin(np.arange(len(flux)), list(brightest.values()))
    rates = model.rates(mags, teffs)
    expected_fill = exposure / model.saturation_time(rates)
    usable = np.flatnonzero(first & np.isfinite(mags) & (np.nanmean(flux > 0, axis=1) > 0.95) &
                            (expected_fill < LARGEST_FILL) & (peak * gain < 0.9 * config['camera']['well_depth_e']))
    print(f"\n{Path(path).name}: {len(usable)} usable stars, {exposure:g} s exposures every {cadence:.1f} s, "
          f"airmass {config['conditions']['airmass']:.2f}, seeing {config['conditions']['seeing_arcsec']:.2f} arcsec")
    if len(usable) < 3:
        return pd.DataFrame()

    flux, mags, teffs, is_target, rates = (values[usable] for values in (flux, mags, teffs, is_target, rates))
    budget, _ = model.star(rates[0])
    noise = model.other_stars(rates, rates[0], budget)
    per_bin = max(2, round(config['exposure']['bin_minutes'] * 60 / cadence))
    order, rows = np.argsort(noise), []
    for star in range(len(usable)):
        others = [other for other in order if other != star][:N_COMPARISON]
        in_bin, binned = measure_scatter(flux[star] / flux[others].sum(axis=0), per_bin)
        row = {'night': Path(path).name, 'mag': mags[star], 'target': bool(is_target[star]),
               'brightness': np.nanmedian(flux[star]) * gain / exposure / rates[star],
               'predicted': 1e3 * np.hypot(noise[star], ensemble_noise(rates[others], noise[others])),
               'in_bin': 1e3 * in_bin, 'binned': 1e3 * binned}
        # The tree was only trained on targets, so it says nothing about other stars
        if 'j_to_zyj_conversion' in config and is_target[star]:
            chosen = np.array(others[:4])
            row['tree'] = 1e3 * prediction_from_DT(pd.DataFrame({
                'Comp stars': [len(chosen)], 'zYJ mag': [convert_j_to_zyj(mags[star], config)],
                'Combined mag': [combined_mag(convert_j_to_zyj(mags[chosen], config))],
                'Teff': [teffs[star]]}))
        rows.append(row)
    return pd.DataFrame(rows)


def summarise(stars, label):
    """Print how well the predictions do for a group of stars."""
    ratio = stars['in_bin'] / stars['predicted']
    spread = 10 ** (1.4826 * np.median(np.abs(np.log10(ratio) - np.median(np.log10(ratio)))))
    correlation = np.corrcoef(np.log(stars['in_bin']), np.log(stars['predicted']))[0, 1]
    print(f"  {label}: in-bin / predicted = {ratio.median():.2f} (spread x{spread:.2f}), binned / predicted = "
          f"{(stars['binned'] / stars['predicted']).median():.2f}, correlation {correlation:.3f}, n = {len(stars)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('files', nargs='+', metavar='FILE')
    parser.add_argument('--instrument', required=True)
    parser.add_argument('--gain', type=float, help='Electrons per ADU (default: from each file)')
    parser.add_argument('--faintest', type=float, default=np.inf, help='Faintest magnitude to include')
    args = parser.parse_args()
    warnings.simplefilter('ignore')

    nights = []
    for path in args.files:
        stars = check_night(path, load_config(instrument=args.instrument), args.gain)
        if not len(stars):
            continue
        stars = stars[stars['mag'] < args.faintest]
        nights.append(stars)
        if len(stars) <= 20:
            print(stars.drop(columns='night').sort_values('mag').to_string(index=False, float_format='%.2f'))
        else:
            groups = stars.groupby(np.floor(stars['mag']))
            table = groups[['brightness', 'predicted', 'in_bin', 'binned']].median()
            print(table.assign(n=groups.size()).to_string(float_format='%.2f'))
            if stars['target'].any():
                print(stars[stars['target']].drop(columns='night').to_string(index=False, float_format='%.2f'))
        print(f"  Brightness / predicted = {stars['brightness'].median():.2f}")
        summarise(stars, 'All stars')
    if len(nights) > 1:
        print()
        summarise(pd.concat(nights), 'All nights')


if __name__ == '__main__':
    main()
