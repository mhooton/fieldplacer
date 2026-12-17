"""
Predicted photometric noise for any instrument, using mphot.

mphot (https://github.com/ppp-one/mphot, Pedersen et al. 2024) gives the noise of a
single star from the telescope, camera, throughput and sky. This module sets mphot up from
an instrument's configuration, converts catalogue magnitudes to electrons per second, and
returns the noise of the target and of each comparison star.
"""
import contextlib
import hashlib
import io
import logging
import re
import shutil
import warnings
import tempfile
from pathlib import Path

import numpy as np

from .paths import CURVES_DIR, home_dir

logger = logging.getLogger(__name__)

# Gaia DR3 zero-points (Vega system, electrons per second) and the effective collecting area
# mphot uses for Gaia. See https://www.cosmos.esa.int/web/gaia/edr3-passbands
GAIA_ZERO_POINTS = {'G': 25.6874, 'BP': 25.3385, 'RP': 24.7479}
GAIA_AREA = 0.7278

# Teff assumed for comparison stars that have none in the catalogue: a typical field star
DEFAULT_COMPARISON_TEFF = 5500.0

# mphot needs a distance, but it has no effect when the star's count rate is given
ANY_DISTANCE = 10.0


def mphot_cache_dir():
    """Get the folder for files that mphot generates."""
    return home_dir() / 'mphot_cache'


def downloaded_filters_dir():
    """Get the folder for filter curves from the SVO Filter Profile Service."""
    return home_dir() / 'filters'


def import_mphot():
    """
    Import mphot, set to keep the files it generates in the user's own folder.

    mphot otherwise writes them into its own installation, which may be read-only.
    """
    try:
        import mphot
        from mphot import paths as mphot_paths
    except ImportError as error:
        raise ImportError(
            "The mphot precision model needs the mphot package: pip install mphot. "
            "Or use --precision ranking."
        ) from error

    for name in ('GRIDS_DIR', 'SYSTEM_RESPONSES_DIR'):
        installed = getattr(mphot_paths, name)
        cached = mphot_cache_dir() / name.lower()
        if installed == cached:
            continue
        cached.mkdir(parents=True, exist_ok=True)
        for path in installed.glob('gaia_*'):  # ship with mphot, and needed for Gaia magnitudes
            if not (cached / path.name).exists():
                shutil.copy(path, cached)
        setattr(mphot_paths, name, cached)
    return mphot


def supplied_curves(kind):
    """List the names of the curves supplied with fieldplacer. kind is 'filters' or 'systems'."""
    # 2mass_j is only there to convert 2MASS magnitudes
    return sorted(path.stem for path in (CURVES_DIR / kind).glob('*.csv') if path.stem != '2mass_j')


# Names of filters in the SVO Filter Profile Service, such as LasCumbres/LasCumbres.PS_z
SVO_NAME = re.compile(r'[\w\-+]+/[\w\-+]+\.[\w\-+.]+')


def download_filter(name):
    """
    Download a filter curve from the SVO Filter Profile Service, and keep it in the user's own folder.

    Curves there can be for the filter alone, or include the detector, telescope or atmosphere. Names
    ending in _filter, and the LasCumbres and Generic ones, are for the filter alone.

    Args:
        name: Name in the service, such as LasCumbres/LasCumbres.PS_z

    Returns:
        Path to the file

    Raises:
        FileNotFoundError: If there is no such filter, or it could not be downloaded
    """
    path = downloaded_filters_dir() / f"{name.replace('/', '_')}.csv"
    if path.is_file():
        return path
    from astroquery.svo_fps import SvoFps
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            table = SvoFps.get_transmission_data(name)
        wavelength = np.asarray(table['Wavelength'].to('um'), dtype=float)
        curve = np.column_stack([wavelength, np.clip(np.asarray(table['Transmission'], dtype=float), 0, None)])
        if len(curve) < 2:
            raise ValueError('the curve is empty')
    except Exception as error:  # astroquery raises many kinds of error for unknown names and lost connections
        raise FileNotFoundError(f"Could not get the filter '{name}' from the SVO Filter Profile Service "
                                f"(http://svo2.cab.inta-csic.es/theory/fps): {error}") from error
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, curve, delimiter=',', fmt='%.8g')
    logger.info(f"Downloaded the filter curve {name}")
    return path


def find_curve(name, kind):
    """
    Find a throughput curve.

    Args:
        name: Path to a CSV file (wavelength in microns, fraction transmitted), or the name of
              one supplied with fieldplacer. Filters can also be named as in the SVO Filter Profile
              Service, such as LasCumbres/LasCumbres.PS_z, and are downloaded the first time.
        kind: 'filters' or 'systems', the folder of supplied curves to look in

    Returns:
        Path to the file
    """
    supplied = CURVES_DIR / kind
    for path in (Path(name).expanduser(), supplied / str(name), supplied / f'{name}.csv'):
        if path.is_file():
            return path
    if kind == 'filters' and SVO_NAME.fullmatch(str(name)):
        return download_filter(str(name))
    raise FileNotFoundError(f"No throughput curve called '{name}'. Supplied {kind}: {', '.join(supplied_curves(kind))}. "
                            f"You can also give the path to a CSV file.")


def read_curve(path):
    """
    Read and check a throughput curve.

    Returns:
        2D array: wavelength in microns, fraction transmitted
    """
    try:
        curve = np.loadtxt(path, delimiter=',', encoding='utf-8-sig', ndmin=2)
    except ValueError as error:
        raise ValueError(f"{path} is not a two-column CSV file of wavelength and transmission: {error}") from error
    if curve.shape[1] != 2 or len(curve) < 2:
        raise ValueError(f"{path} must have two columns and at least two rows")
    if curve[:, 0].max() > 100:
        raise ValueError(f"{path} must give wavelengths in microns, not nanometres or angstroms")
    if curve[:, 1].max() > 1.05:
        raise ValueError(f"{path} must give transmission as a fraction, not a percentage")
    return curve


def close_curve(curve):
    """
    Add zeros just beyond each end of a curve.

    mphot otherwise continues the last value to 3 microns, where the sky is very bright.
    """
    curve = curve[np.argsort(curve[:, 0], kind='stable')]
    return np.vstack([[curve[0, 0] - 1e-6, 0.0], curve, [curve[-1, 0] + 1e-6, 0.0]])


def transmits_beyond_silicon(filter_curve):
    """Whether a filter lets through light that silicon detectors (CCD and CMOS) hardly detect."""
    curve = read_curve(find_curve(filter_curve, 'filters'))
    return bool(np.interp(1.05, curve[:, 0], curve[:, 1], left=0, right=0) > 0.3)


def system_response(mphot, efficiency, filter_curve, scale=1.0):
    """
    Register the instrument's overall throughput with mphot.

    Args:
        mphot: The mphot package
        efficiency: Throughput of the telescope and camera without the filter, as a curve name,
                    a path, or a single number for all wavelengths
        filter_curve: Filter curve name or path
        scale: Factor to multiply the throughput by

    Returns:
        Name that mphot knows the throughput by. It is derived from the curves themselves, so
        editing a curve never reuses results from the old version.
    """
    if isinstance(efficiency, (int, float)):
        eff = np.array([[0.2, efficiency], [3.0, efficiency]], dtype=float)
    else:
        eff = close_curve(read_curve(find_curve(efficiency, 'systems')))
    eff = np.column_stack([eff[:, 0], np.clip(eff[:, 1], 0, None) * scale])
    filt = close_curve(read_curve(find_curve(filter_curve, 'filters')))
    filt = np.column_stack([filt[:, 0], np.clip(filt[:, 1], 0, None)])

    digest = hashlib.sha256(eff.tobytes() + b'|' + filt.tobytes()).hexdigest()[:16]
    name = f'fieldplacer_{digest}_filter'
    if not mphot.paths.system_response_path(name).exists():
        with tempfile.TemporaryDirectory() as folder:
            eff_path, filter_path = Path(folder) / f'fieldplacer_{digest}.csv', Path(folder) / 'filter.csv'
            np.savetxt(eff_path, eff, delimiter=',')
            np.savetxt(filter_path, filt, delimiter=',')
            mphot.generate_system_response(str(eff_path), str(filter_path))
    return name


def equivalent_airmass(mphot, airmass, altitude):
    """
    Get the airmass at Paranal with the same amount of atmosphere, as mphot's model needs.

    mphot only covers 1 to 3. Very high sites look through less than that, so use the nearest value.
    """
    converted = mphot.convert_airmass(airmass, altitude)
    nearest = float(np.clip(converted, 1.0, 3.0))
    if abs(converted / nearest - 1) > 0.1:
        logger.warning(f"mphot does not cover airmass {airmass:.2f} at an altitude of {altitude:.0f} m, so the nearest "
                       f"conditions it does cover are used")
    return nearest


def _grids(mphot, name):
    """Load mphot's grids for a bandpass, making them if needed. Returns coords, fluxes, sky radiances."""
    from mphot import grid, paths
    if not paths.grid_path(name, 'flux', 'coords').is_file():
        logger.info("Preparing mphot for this instrument. This is only needed once.")
        with contextlib.redirect_stdout(io.StringIO()):  # mphot prints a progress bar
            mphot.generate_grids(name)
    return grid.load_grids(name)


def _grid_fluxes(mphot, name, pwv, airmass):
    """
    Model count rates in a bandpass for each of mphot's stellar temperatures.

    Returns:
        teffs, fluxes: Temperatures (K), and electrons/s/m2 for a star at the model's distance
    """
    from mphot import grid
    coords, fluxes, _ = _grids(mphot, name)
    # Temperatures outside this range are clipped, as no target or comparison star has them
    teffs = np.unique(coords[..., 2])
    teffs = teffs[(teffs >= 1500) & (teffs <= 15000)]
    return teffs, np.array([grid.interpolate_grid(coords, fluxes, pwv, airmass, t) for t in teffs])


def count_rates(mphot, response, mags, teffs, band, conditions, altitude, area):
    """
    Electrons per second detected from stars of given magnitude and temperature.

    The colour of each star is accounted for using the model spectrum for its temperature,
    scaled to its catalogue magnitude.

    Args:
        mphot: The mphot package
        response: Throughput name from system_response
        mags: Catalogue magnitudes
        teffs: Effective temperatures (K)
        band: Catalogue band of mags: 'J' (2MASS), 'G', 'BP' or 'RP' (Gaia)
        conditions: Dictionary with pwv_mm and airmass
        altitude: Altitude of the observatory (m)
        area: Collecting area (m2)

    Returns:
        Array of electrons per second
    """
    from mphot import paths
    airmass = equivalent_airmass(mphot, conditions['airmass'], altitude)
    grid_teffs, instrument = _grid_fluxes(mphot, response, conditions['pwv_mm'], airmass)

    # The same model stars in the catalogue band, which is above most of the atmosphere
    if band == 'J':
        reference = system_response(mphot, 1.0, '2mass_j')
    else:
        reference = f'gaia_{band.lower()}_inverse_atmosphere_paranal'
    _, catalogue = _grid_fluxes(mphot, reference, 0.05, 1.0)

    # Count rate of a magnitude 0 star in the catalogue band, per m2
    if band == 'J':
        vega = mphot.vega_mag(str(paths.system_response_path(reference)), {'pwv': 0.05, 'airmass': 1.0},
                              N_star=1.0, sky_radiance=1.0, A=1.0)
        zero_point = vega['vega_flux [e/s]']
    else:
        zero_point = 10 ** (0.4 * GAIA_ZERO_POINTS[band]) / GAIA_AREA

    ratio = np.interp(teffs, grid_teffs, instrument / catalogue)
    return area * zero_point * 10 ** (-0.4 * np.asarray(mags, dtype=float)) * ratio


class MphotNoise:
    """Noise of stars observed with one instrument in fixed conditions."""

    def __init__(self, config):
        """
        Args:
            config: Configuration dictionary with the telescope, camera, throughput, conditions
                    and exposure sections of an instrument profile
        """
        self.mphot = import_mphot()
        self.telescope, self.camera = config['telescope'], config['camera']
        self.conditions, self.exposure = config['conditions'], config['exposure']
        self.band = config['band']
        self.altitude = self.telescope['altitude_m']

        throughput = config['throughput']
        self.response = system_response(self.mphot, throughput['efficiency'], throughput['filter'],
                                        throughput.get('scale', 1.0))
        radii = self.telescope['primary_diameter_m'] / 2, self.telescope['secondary_diameter_m'] / 2
        self.area = np.pi * (radii[0] ** 2 - radii[1] ** 2)

        scale = config['detector']['pixel_scale_arcsec']
        seeing = self.conditions['seeing_arcsec']
        self.props = {
            'name': self.response,
            'plate_scale': scale,
            'N_dc': self.camera['dark_current_e_per_s'],
            'N_rn': self.camera['read_noise_e'],
            'well_depth': self.camera['well_depth_e'],
            'well_fill': self.exposure['well_fill'],
            'read_time': self.camera['readout_time_s'],
            'r0': radii[0],
            'r1': radii[1],
            # mphot takes the aperture radius in units of the seeing
            'ap_rad': config['aperture']['radius_pixels'] * scale / seeing,
            'min_exp': self.exposure.get('min_s') or 0,
            'max_exp': self.exposure.get('max_s') or np.inf,
        }
        self.sky = {'pwv': self.conditions['pwv_mm'], 'airmass': self.conditions['airmass'], 'seeing': seeing}

        # Sky brightness, in electrons per second per pixel. The star's temperature makes no difference.
        coords, _, radiances = _grids(self.mphot, self.response)
        radiance = self.mphot.interpolate_grid(
            coords, radiances, self.conditions['pwv_mm'],
            equivalent_airmass(self.mphot, self.conditions['airmass'], self.altitude), 5000.0)
        self.sky_rate = float(radiance * self.area * scale ** 2)

    def rates(self, mags, teffs):
        """Electrons per second from stars, replacing any missing temperatures."""
        teffs = np.atleast_1d(np.asarray(np.ma.filled(teffs, np.nan), dtype=float))
        teffs = np.where(np.isfinite(teffs) & (teffs > 0), teffs, DEFAULT_COMPARISON_TEFF)
        return count_rates(self.mphot, self.response, np.atleast_1d(mags), teffs, self.band,
                           self.conditions, self.altitude, self.area)

    def star(self, rate, exposure_time=None):
        """
        Noise of one star, from mphot.

        Args:
            rate: Electrons per second from the star
            exposure_time: Exposure time (s). If None, the fixed time in the profile, or else the
                           time that fills the star's brightest pixel to the chosen level.

        Returns:
            binned: Dictionary of fractional noise in one time bin, by source of noise
            components: Dictionary of values used, as returned by mphot
        """
        if exposure_time is None:
            exposure_time = self.exposure.get('time_s')
        _, binned, components = self.mphot.get_precision(
            self.props, self.sky, 5000.0, ANY_DISTANCE, binning=self.exposure['bin_minutes'],
            N_star=float(rate), N_sky=self.sky_rate, h=self.altitude, exp_time=exposure_time)
        return binned, components

    def other_stars(self, rates, reference_rate, reference_budget):
        """
        Noise of many stars in the same exposure, scaled from the noise of one.

        This gives the same result as calling star for each, but is much faster in crowded fields.

        Args:
            rates: Electrons per second from each star
            reference_rate: Electrons per second from the star that was given to star
            reference_budget: Dictionary of noise by source, as returned by star

        Returns:
            Array of fractional noise in one time bin
        """
        fainter = reference_rate / np.asarray(rates, dtype=float)
        background = sum(reference_budget[source] ** 2 for source in ('Sky', 'Dark current', 'Read noise'))
        return np.sqrt(reference_budget['Star'] ** 2 * fainter + reference_budget['Scintillation'] ** 2
                       + background * fainter ** 2)

    def saturation_time(self, rate, fill=1.0):
        """Exposure time (s) that fills the brightest pixel of a star to a level. rate can be an array."""
        return self.mphot.integration_time(self.sky['seeing'], rate, self.sky_rate, self.props['N_dc'],
                                           self.props['plate_scale'], self.props['well_depth'], fill)

    def best_exposure_time(self, rate):
        """Exposure time (s) that suits a star, within the profile's limits. rate can be an array."""
        return np.clip(self.saturation_time(rate, self.props['well_fill']),
                       self.props['min_exp'], self.props['max_exp'])


def ensemble_noise(rates, noises):
    """
    Fractional noise of the summed flux of several comparison stars.

    Args:
        rates: Electrons per second from each star
        noises: Fractional noise of each star

    Returns:
        Fractional noise of the sum, assuming the noise of each star is independent
    """
    rates, noises = np.asarray(rates, dtype=float), np.asarray(noises, dtype=float)
    return np.sqrt(np.sum((rates * noises) ** 2)) / np.sum(rates)
