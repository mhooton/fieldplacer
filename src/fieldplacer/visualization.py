import numpy as np
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.patches import Circle, Rectangle, Polygon, Patch
from matplotlib.colors import Normalize
from astroquery.skyview import SkyView
from astropy.wcs import WCS
from astropy.coordinates import SkyCoord
import astropy.units as u
import logging

# Must come after the astroquery import, which sets up its own logger
logging.getLogger("astroquery").setLevel(logging.ERROR)

# Get logger for this module
logger = logging.getLogger(__name__)

from .comparison_star_selection import calculate_expansion_factor, magnitude_limits, stars_in_magnitude_range
from .coordinate_utils import pixel_to_sky, sky_to_pixel, create_wcs, sky_to_offset, offset_to_sky
from .gaia_queries import get_field_jmag
from .precision_models import describe_score
from .utils import create_run_directory, describe_target, file_name, output_suffix, target_name

# In fields with more comparison stars than this, only those used at the optimal position are labelled
MAX_LABELLED_STARS = 100

# Height in pixels of the empty frame used when no sky survey image is available
BLANK_FIELD_PIXELS = 1000


def create_blank_field_wcs(center_ra, center_dec, height):
    """
    Create a north-up WCS for plotting the field without a sky survey image.

    Args:
        center_ra: Field centre RA (degrees), placed at pixel (0, 0)
        center_dec: Field centre Dec (degrees)
        height: Field height (degrees), spanning BLANK_FIELD_PIXELS pixels

    Returns:
        astropy.wcs.WCS object
    """
    scale = height / BLANK_FIELD_PIXELS
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [1, 1]
    wcs.wcs.crval = [center_ra, center_dec]
    wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    wcs.wcs.cdelt = [-scale, scale]
    wcs.wcs.cunit = ['deg', 'deg']
    return wcs


def create_optimization_visualization(gaia_id, config, opt_result, output_path=None, output_dir=None):
    """
    Create a PNG visualization showing the queried field with sky survey background,
    stars, and optimal detector position.

    Args:
        gaia_id: Gaia DR2 source_id of target star
        config: Configuration dictionary
        opt_result: Dictionary returned from optimize_target_position()
        output_path: Path to output PNG file (if None, auto-generate)
        output_dir: Directory for the auto-generated file (if None, creates default run dir)
    """

    logger.info("\n=== Creating Optimization Visualization ===")

    # Auto-generate output filename if not provided
    if output_path is None:
        run_dir = create_run_directory(file_name(gaia_id, config), output_dir=output_dir, config=config)
        output_path = run_dir / f'optimization_viz_{file_name(gaia_id, config)}_{output_suffix(config)}.png'

    # Query expanded field for comparison stars
    expansion = calculate_expansion_factor(config)
    target_mag = opt_result['target_mag']
    field_stars = get_field_jmag(gaia_id, config, expansion_factor=expansion,
                                 use_local_db=config.get('use_local_db', True),
                                 max_mag=magnitude_limits(target_mag, config)[1])

    # Get target info from opt_result — avoids redundant Gaia query
    target_ra = opt_result['target_ra']
    target_dec = opt_result['target_dec']
    optimal_x = opt_result['optimal_x']
    optimal_y = opt_result['optimal_y']

    # Filter comparison stars by magnitude
    comp_stars = stars_in_magnitude_range(field_stars, gaia_id, target_mag, config)

    # Calculate field size for sky survey query
    all_ra = field_stars['ra']
    all_dec = field_stars['dec']
    # Measure the field on the sky relative to the target, which works at any declination
    east, north = sky_to_offset(np.asarray(all_ra, dtype=float), np.asarray(all_dec, dtype=float),
                                target_ra, target_dec)

    # Show at least one detector field of view, as a sparse field may span almost nothing
    width = max(np.ptp(east), config['field_of_view']['width_arcmin'] / 60)
    height = max(np.ptp(north), config['field_of_view']['height_arcmin'] / 60)

    # Add margin
    margin_factor = 1.1
    width *= margin_factor
    height *= margin_factor

    # Center position
    center_ra, center_dec = offset_to_sky(np.mean(east), np.mean(north), target_ra, target_dec)

    logger.info(f"Querying sky survey at RA={center_ra:.6f}, Dec={center_dec:.6f}")
    logger.info(f"Field size: {width * 60:.2f}' × {height * 60:.2f}'")

    # Query sky survey image
    try:
        center_coord = SkyCoord(center_ra, center_dec, unit='deg', frame='icrs')
        img_list = SkyView.get_images(
            position=center_coord,
            survey='DSS2 Red',
            width=width * u.deg,
            height=height * u.deg,
            pixels=[1000, 1000]
        )

        if len(img_list) == 0:
            raise ValueError("No image returned from SkyView")

        survey_hdu = img_list[0][0]
        survey_data = survey_hdu.data
        survey_wcs = WCS(survey_hdu.header)

        logger.info("Sky survey image retrieved successfully")

    except Exception as e:
        logger.info(f"Warning: Could not retrieve sky survey image: {e}")
        logger.info("Creating visualization without background image")
        survey_data = None

    # Create WCS for optimal detector position
    detector_wcs = create_wcs(target_ra, target_dec, optimal_x, optimal_y, config)

    # Get detector parameters
    det_width = config['detector']['width_pixels']
    det_height = config['detector']['height_pixels']
    aperture_radius = config['aperture']['radius_pixels']
    pixel_scale_arcsec = config['detector']['pixel_scale_arcsec']

    # Create figure with proportional dimensions based on field size
    aspect_ratio = width / height
    if aspect_ratio >= 1:
        fig_width = 14
        fig_height = 14 / aspect_ratio
    else:
        fig_height = 14
        fig_width = 14 * aspect_ratio

    # Without a survey image, use an empty frame covering the same field
    if survey_data is None:
        survey_wcs = create_blank_field_wcs(center_ra, center_dec, height)

    # Create figure with WCS projection
    fig = plt.figure(figsize=(fig_width, fig_height))
    ax = plt.subplot(projection=survey_wcs)

    if survey_data is not None:
        # Plot sky survey image
        ax.imshow(survey_data, origin='lower', cmap='gray',
                  vmin=np.percentile(survey_data, 5),
                  vmax=np.percentile(survey_data, 99.5))
    else:
        ax.set_facecolor('black')
        ax.set_aspect('equal')
        half_height = BLANK_FIELD_PIXELS / 2
        half_width = half_height * aspect_ratio
        ax.set_xlim(-half_width, half_width)
        ax.set_ylim(-half_height, half_height)

    # Invert the Y-axis to match detector orientation, if south is up
    if config['wcs']['pc2_2'] < 0:
        ax.invert_yaxis()

    # Configure RA/Dec display
    ax.coords[0].set_format_unit(u.deg)
    ax.coords[1].set_format_unit(u.deg)
    ax.coords[0].set_major_formatter('d.ddd')
    ax.coords[1].set_major_formatter('d.ddd')

    # Set equal aspect for RA/Dec (accounting for declination)
    # ax.set_aspect('equal')  # This should work with WCS projection

    # Plot all queried stars
    ax.plot(all_ra, all_dec, 'o', color='cyan', markersize=3,
            alpha=0.6, label='All queried stars', transform=ax.get_transform('world'))

    # Plot comparison stars with circles and full Gaia IDs
    if len(comp_stars) > MAX_LABELLED_STARS:
        comp_stars = comp_stars[np.isin(comp_stars['source_id'], opt_result['comparison_star_ids'])]
    for ra, dec, source_id in zip(comp_stars['ra'], comp_stars['dec'], comp_stars['source_id']):
        # Convert aperture radius to sky coordinates (approximate)
        aperture_radius_deg = aperture_radius * pixel_scale_arcsec / 3600.0

        # Draw circle around comparison star
        circle = Circle((ra, dec), aperture_radius_deg, fill=False,
                        edgecolor='blue', linewidth=1.5, alpha=0.8,
                        transform=ax.get_transform('world'))
        ax.add_patch(circle)

        # Add star marker
        ax.plot(ra, dec, '*', color='blue', markersize=10, alpha=0.9,
                transform=ax.get_transform('world'))

        # Add full Gaia ID label
        label = str(source_id)
        ax.annotate(label, xy=(ra, dec), xycoords=ax.get_transform('world'),
                    xytext=(15, 0), textcoords='offset points',  # 15 points to the right
                    fontsize=6, color='blue', alpha=0.8,
                    verticalalignment='center',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                              alpha=0.7, edgecolor='blue'))

    # Plot target star
    aperture_radius_deg = aperture_radius * pixel_scale_arcsec / 3600.0
    target_circle = Circle((target_ra, target_dec), aperture_radius_deg,
                           fill=False, edgecolor='red', linewidth=2.5, alpha=0.95,
                           transform=ax.get_transform('world'))
    ax.add_patch(target_circle)

    ax.plot(target_ra, target_dec, '*', color='red', markersize=15,
            alpha=0.95, label='Target star', transform=ax.get_transform('world'))

    # Add target label with full Gaia ID
    target_label = f"Target\n{target_name(gaia_id, config) or gaia_id}"
    ax.annotate(target_label, xy=(target_ra, target_dec), xycoords=ax.get_transform('world'),
                xytext=(15, 0), textcoords='offset points',  # 15 points to the right
                fontsize=8, color='red', weight='bold',
                verticalalignment='center',
                bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                          alpha=0.8, edgecolor='red'))

    # Draw detector boundary at optimal position
    # Get detector center from optimization result
    detector_center_ra = opt_result['detector_center_ra']
    detector_center_dec = opt_result['detector_center_dec']

    # Draw detector boundary at optimal position
    # Get detector corners in detector coordinates (X, Y order)
    detector_corners_x = np.array([0, det_width, det_width, 0, 0])
    detector_corners_y = np.array([0, 0, det_height, det_height, 0])

    # Convert to RA/Dec using the detector WCS
    # This WCS has target at position (optimal_x, optimal_y)
    detector_corners_ra, detector_corners_dec = pixel_to_sky(
        detector_corners_x, detector_corners_y, detector_wcs
    )

    # Debug: print corner positions
    logger.info(f"Detector corners RA range: [{np.min(detector_corners_ra):.6f}, {np.max(detector_corners_ra):.6f}]")
    logger.info(f"Detector corners Dec range: [{np.min(detector_corners_dec):.6f}, {np.max(detector_corners_dec):.6f}]")
    logger.info(f"Target RA/Dec: ({target_ra:.6f}, {target_dec:.6f})")
    logger.info(f"Detector center RA/Dec: ({detector_center_ra:.6f}, {detector_center_dec:.6f})")

    # Plot detector FOV
    ax.plot(detector_corners_ra, detector_corners_dec,
            color='lime', linewidth=2.5, linestyle='--',
            alpha=0.9, label='Detector FOV (optimal)',
            transform=ax.get_transform('world'))

    # Mark detector center with X
    ax.plot(detector_center_ra, detector_center_dec, 'x',
            color='lime', markersize=18, markeredgewidth=3, alpha=0.9,
            transform=ax.get_transform('world'))

    # Mark detector center with X
    detector_center_ra = opt_result['detector_center_ra']
    detector_center_dec = opt_result['detector_center_dec']
    ax.plot(detector_center_ra, detector_center_dec, 'x',
            color='lime', markersize=18, markeredgewidth=3, alpha=0.9,
            transform=ax.get_transform('world'))

    # Labels and title
    ax.coords[0].set_axislabel('RA (deg)', fontsize=12)
    ax.coords[1].set_axislabel('Dec (deg)', fontsize=12)

    ax.set_title(f'Optimal Detector Positioning - {describe_target(gaia_id, config)}\n'
                 f'{describe_score(opt_result)} | '
                 f'Comparison stars: {opt_result["n_comparison_stars"]}',
                 fontsize=14, weight='bold')

    # Grid
    ax.coords.grid(color='white', alpha=0.3, linestyle=':', linewidth=0.5)

    # Create secondary axes for Detector X/Y coordinates
    # We need to create transformation functions with bounds checking
    def ra_to_detx(ra_vals):
        """Transform RA to detector X coordinate"""
        if isinstance(ra_vals, (int, float)):
            ra_vals = np.array([ra_vals])
        # For each RA, use the mean Dec to get approximate X
        dec_vals = np.full_like(ra_vals, target_dec)
        x_vals, _ = sky_to_pixel(ra_vals, dec_vals, detector_wcs)
        # Replace any invalid values with reasonable bounds
        x_vals = np.where(np.isfinite(x_vals), x_vals,
                          np.where(x_vals > 0, det_width, 0))
        return x_vals

    def detx_to_ra(x_vals):
        """Transform detector X to RA"""
        if isinstance(x_vals, (int, float)):
            x_vals = np.array([x_vals])
        # For each X, use center Y to get RA
        y_vals = np.full_like(x_vals, optimal_y)
        ra_vals, _ = pixel_to_sky(x_vals, y_vals, detector_wcs)
        # Ensure finite values
        ra_vals = np.where(np.isfinite(ra_vals), ra_vals, target_ra)
        return ra_vals

    def dec_to_dety(dec_vals):
        """Transform Dec to detector Y coordinate"""
        if isinstance(dec_vals, (int, float)):
            dec_vals = np.array([dec_vals])
        # For each Dec, use the mean RA to get approximate Y
        ra_vals = np.full_like(dec_vals, target_ra)
        _, y_vals = sky_to_pixel(ra_vals, dec_vals, detector_wcs)
        # Replace any invalid values with reasonable bounds
        y_vals = np.where(np.isfinite(y_vals), y_vals,
                          np.where(y_vals > 0, det_height, 0))
        return y_vals

    def dety_to_dec(y_vals):
        """Transform detector Y to Dec"""
        if isinstance(y_vals, (int, float)):
            y_vals = np.array([y_vals])
        # For each Y, use center X to get Dec
        x_vals = np.full_like(y_vals, optimal_x)
        _, dec_vals = pixel_to_sky(x_vals, y_vals, detector_wcs)
        # Ensure finite values
        dec_vals = np.where(np.isfinite(dec_vals), dec_vals, target_dec)
        return dec_vals

    # # Create secondary X axis (top) for detector X
    # try:
    #     ax_top = ax.secondary_xaxis('top', functions=(ra_to_detx, detx_to_ra))
    #     ax_top.set_xlabel('Detector X (pixels)', fontsize=12)
    # except Exception as e:
    #     print(f"Warning: Could not create secondary X axis: {e}")
    #
    # # Create secondary Y axis (right) for detector Y
    # try:
    #     ax_right = ax.secondary_yaxis('right', functions=(dec_to_dety, dety_to_dec))
    #     ax_right.set_ylabel('Detector Y (pixels)', fontsize=12)
    # except Exception as e:
    #     print(f"Warning: Could not create secondary Y axis: {e}")

    # Legend
    ax.legend(loc='upper left', fontsize=10, fancybox=True,
              framealpha=0.8)

    # Add info text box
    info_text = (f"Aperture radius: {aperture_radius} px\n"
                 f"Detector: {det_width}×{det_height} px\n"
                 f"Distance to hazard: {opt_result['distance_to_hazard']:.1f} px\n"
                 f"Optimal position: ({optimal_x:.1f}, {optimal_y:.1f})\n"
                 f"Target offset: ({opt_result['target_offset_x']:.1f}, {opt_result['target_offset_y']:.1f}) px\n"
                 f"Detector center: ({opt_result['detector_center_ra']:.6f}°, {opt_result['detector_center_dec']:.6f}°)")
    ax.text(0.02, 0.02, info_text, transform=ax.transAxes,
            fontsize=9, verticalalignment='bottom',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
            color='black')

    try:
        plt.tight_layout()
    except ValueError:
        logger.info("Warning: tight_layout failed, saving without layout adjustment")

    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()

    logger.info(f"Visualization saved to: {output_path}")

def save_precision_map_png(precision_map, config, gaia_id, optimal_x_det, optimal_y_det,
                          best_precision, det_width, det_height, output_dir=None, score_name='precision'):
    """
    Create a PNG visualization of the precision map.

    Args:
        precision_map: 2D array of precision values (coarse grid)
        config: Configuration dictionary
        gaia_id: Gaia DR2 source_id
        optimal_x_det: Optimal X position (detector coordinates)
        optimal_y_det: Optimal Y position (detector coordinates)
        best_precision: Best precision value
        det_width: Full detector width (detector pixels)
        det_height: Full detector height (detector pixels)
        output_dir: Output directory (if None, creates default run dir)
        score_name: What the map shows: 'precision' or 'combined magnitude'
    """


    logger.info("\n=== Creating Precision Map PNG ===")

    # Get parameters
    coarse_height, coarse_width = precision_map.shape
    edge_padding = config['detector']['edge_padding_pixels']
    aperture_radius = config['aperture']['radius_pixels']
    grid_spacing = config['optimization']['grid_spacing_pixels']

    # Calculate vmin and vmax
    finite_mask = np.isfinite(precision_map)
    if not np.any(finite_mask):
        logger.info("ERROR: No finite precision values in map")
        return

    finite_values = precision_map[finite_mask]
    vmin = np.min(finite_values)
    vmax = np.max(finite_values)

    logger.info(f"Precision range: [{vmin:.6f}, {vmax:.6f}]")

    # Create figure with proportional dimensions
    # Base size on detector aspect ratio
    aspect_ratio = det_width / det_height
    if aspect_ratio >= 1:
        # Wider than tall
        fig_width = 12
        fig_height = 12 / aspect_ratio
    else:
        # Taller than wide
        fig_height = 12
        fig_width = 12 * aspect_ratio

    fig, ax = plt.subplots(figsize=(fig_width, fig_height))

    # Create RGB image manually to handle NaN coloring
    cmap = plt.colormaps.get_cmap('viridis')
    norm = Normalize(vmin=vmin, vmax=vmax)

    # Initialize RGB array
    rgb_image = np.ones((coarse_height, coarse_width, 3))

    # Fill in valid precision values with colormap
    for i in range(coarse_height):
        for j in range(coarse_width):
            if np.isfinite(precision_map[i, j]):
                rgb_image[i, j, :3] = cmap(norm(precision_map[i, j]))[:3]
            else:
                # NaN pixels (bad pixels or no comparison stars) -> red
                rgb_image[i, j] = [1.0, 0.0, 0.0]

    # Display the image with extent in detector coordinates
    # The coarse grid starts at (first_x, first_y) and ends at (last_x, last_y)
    first_x = edge_padding + aperture_radius
    last_x = det_width - edge_padding - aperture_radius
    first_y = edge_padding + aperture_radius
    last_y = det_height - edge_padding - aperture_radius

    im = ax.imshow(rgb_image, origin='lower',
                   extent=[first_x, last_x, first_y, last_y],
                   aspect='equal', interpolation='nearest')

    # Draw edge padding box (safe zone boundary) - in detector coordinates
    padding_rect = Rectangle(
        (edge_padding, edge_padding),
        det_width - 2 * edge_padding,
        det_height - 2 * edge_padding,
        linewidth=2, edgecolor='black', facecolor='none',
        linestyle='--', label='Edge padding boundary'
    )
    ax.add_patch(padding_rect)

    # Mark optimal position with a cross - in detector coordinates
    ax.plot(optimal_x_det, optimal_y_det, 'wx', markersize=20, markeredgewidth=3,
            label=f'Optimal position ({optimal_x_det:.1f}, {optimal_y_det:.1f})')

    # Axis labels (detector coordinates)
    ax.set_xlabel('Detector X Position (pixels)', fontsize=12)
    ax.set_ylabel('Detector Y Position (pixels)', fontsize=12)
    ax.set_title(f'Precision Map - {describe_target(gaia_id, config)}\n'
                f'Grid spacing: {grid_spacing} px | Best {score_name}: {best_precision:.6f}',
                fontsize=14, weight='bold')

    # Set axis limits to full detector dimensions (shows untested edge regions)
    ax.set_xlim(0, det_width)
    ax.set_ylim(0, det_height)

    # Add colorbar for valid precision values
    from matplotlib.cm import ScalarMappable
    sm = ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Precision' if score_name == 'precision' else "Comparison stars' combined magnitude", fontsize=12)

    # Add legend
    legend_elements = [
        ax.get_legend_handles_labels()[0][0],  # Edge padding box
        ax.get_legend_handles_labels()[0][1],  # Optimal position
        Patch(facecolor='red', edgecolor='black', label='Invalid (bad pixels/no comps)')
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=10)

    # Grid
    ax.grid(True, alpha=0.3, linestyle=':', linewidth=0.5, color='white')

    # Generate output filename
    run_dir = create_run_directory(file_name(gaia_id, config), output_dir=output_dir, config=config)
    png_output_path = run_dir / f'precision_map_{file_name(gaia_id, config)}_{output_suffix(config)}.png'

    try:
        plt.tight_layout()
    except ValueError:
        logger.info("Warning: tight_layout failed, saving without layout adjustment")

    plt.savefig(png_output_path, dpi=150, bbox_inches='tight')
    plt.close()

    logger.info(f"Precision map PNG saved to: {png_output_path}")


# How each target is shown: its colour and marker, so that the colour is not needed to tell them apart
TARGET_STYLES = {
    'clean': ('#2a78d6', 'o'),
    'SNR too low': ('#2a78d6', 'v'),
    'bad pixels': ('#d9730d', 's'),
    'too bright': ('#c22f30', 'D'),
    'off the detector': ('#6b6a66', 'X'),
}


def target_label(star):
    """Get what to call a target in the results of a group: the name that the user gave, or else its Gaia ID."""
    return star.get('name') or str(star['gaia_id'])


def create_group_visualization(result, config, bad_pixel_map, output_path):
    """
    Create a PNG picture of where each target in a group falls on the detector.

    With a dither, it shows every position of each target, and a closer look at those of one target.

    Args:
        result: Dictionary returned from group.optimize_group()
        config: Configuration dictionary
        bad_pixel_map: 2D boolean array where True = bad pixel
        output_path: Path to output PNG file
    """
    ink, muted = '#1f1f1e', '#6b6a66'
    width, height = config['detector']['width_pixels'], config['detector']['height_pixels']
    padding, size = config['detector']['edge_padding_pixels'], max(width, height)
    # Show targets just off the detector, but not those so far away that the detector would look tiny
    space = 0.35 * size
    dither = result.get('dither')

    def near(stars):
        return [star for star in stars
                if -space <= star['x'] <= width + space and -space <= star['y'] <= height + space]

    # Each target, or each target at each position of a dither
    places = [target for position in dither['positions'] for target in position['targets']] if dither \
        else result['targets']
    shown = near(places)
    xs, ys = ([0, side, *(star[axis] for star in shown)] for axis, side in (('x', width), ('y', height)))
    margin = 0.05 * size
    limits = [(min(values) - margin, max(values) + margin) for values in (xs, ys)]

    shape = np.ptp(limits[0]) / np.ptp(limits[1])
    tall, wide = 8 / max(shape, 1) + 1, 8 * min(shape, 1) + 1
    if dither:
        fig, (ax, closer) = plt.subplots(1, 2, figsize=(wide + 4.5, tall), width_ratios=(wide, 4.5))
        followed = next(star for star in result['targets'] if star['gaia_id'] == dither['target_followed'])
        _show_dither(closer, dither, target_label(followed), config, bad_pixel_map)
    else:
        fig, ax = plt.subplots(figsize=(wide, tall))
    ax.add_patch(Rectangle((0, 0), width, height, facecolor='#f6f5f2', edgecolor=ink, linewidth=1.5))
    ax.add_patch(Rectangle((padding, padding), width - 2 * padding, height - 2 * padding, fill=False,
                           edgecolor=muted, linewidth=0.8, linestyle='--'))

    # Single bad pixels would be too small to see, so mark blocks that have any
    block = max(1, size // 250)
    y, x = np.nonzero(bad_pixel_map)
    blocks = np.full((height // block + 1, width // block + 1), np.nan)
    blocks[y // block, x // block] = 1
    ax.imshow(blocks, origin='lower', cmap='gray', vmin=0, vmax=2, interpolation='nearest', zorder=2,
              extent=(0, blocks.shape[1] * block, 0, blocks.shape[0] * block))

    handles = []
    if len(x):
        handles.append(ax.scatter([], [], s=20, color='#808080', marker='s', label='bad pixels'))
    for status, (colour, marker) in TARGET_STYLES.items():
        stars = [star for star in shown if star['status'] == status]
        n = sum(star['status'] == status for star in places)
        if n:
            label = {'clean': 'target', 'bad pixels': 'target with bad pixels'}.get(status, f'target, {status}')
            if dither:
                label = label.replace('target', 'target at one position', 1)
            handles.append(ax.scatter([star['x'] for star in stars], [star['y'] for star in stars],
                                      s=14 if dither else 75, color=colour, marker=marker, edgecolor='white',
                                      linewidth=0.3 if dither else 1, zorder=4, label=f'{label} ({n})'))
    ax.set(xlim=limits[0], ylim=limits[1], aspect='equal', xlabel='Detector X (pixels)', ylabel='Detector Y (pixels)')
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=muted)
    title = f"{result['n_clean']} of {result['n_targets']} targets observed cleanly"
    if dither:
        title += f" at all {dither['n_positions']} positions"
    if result['exposure_time_s'] is not None:
        title += f", in {result['exposure_time_s']:.3g} s exposures"
    ax.set_title(f"{title}\n{'First detector' if dither else 'Detector'} center: "
                 f"RA {result['detector_center_ra']:.5f}°, Dec {result['detector_center_dec']:.5f}°",
                 loc='left', fontsize=11, color=ink)
    below = -0.65 / (ax.get_position().height * fig.get_figheight())  # inches, to clear the axis label
    ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, below), ncols=2 if dither else 3,
              frameon=False, fontsize=9)
    _label_targets(ax, shown, {star['gaia_id']: target_label(star) for star in result['targets']}, ink)
    fig.savefig(output_path, dpi=150, facecolor='white', bbox_inches='tight')
    plt.close(fig)


def _label_targets(ax, places, names, colour):
    """Label each target with its name, beside all of its positions, where it covers the fewest others."""
    ax.figure.canvas.draw()  # so that the sizes of labels are known
    half = 5 * ax.figure.dpi / 72  # about the size of a marker, in the units of the picture
    if not places:
        return
    middles = ax.transData.transform([(place['x'], place['y']) for place in places])
    taken = np.hstack([middles - half, middles + half])  # left, bottom, right and top of everything drawn so far
    for gaia_id in dict.fromkeys(place['gaia_id'] for place in sorted(places, key=lambda place: place['x'])):
        x, y = zip(*((place['x'], place['y']) for place in places if place['gaia_id'] == gaia_id))
        beside = 7 if len(x) == 1 else -3
        choices = []
        for height, up, va in ((max(y), 5, 'bottom'), (min(y), -5, 'top')):
            for side, across, ha in ((min(x), beside, 'left'), (max(x), -beside, 'right')):
                label = ax.annotate(names[gaia_id], (side, height), (across, up), textcoords='offset points', ha=ha,
                                    va=va, fontsize=7, color=colour, zorder=5, annotation_clip=False,
                                    path_effects=[patheffects.withStroke(linewidth=2.5, foreground='white')])
                box = label.get_window_extent().extents
                covered = ((taken[:, :2] < box[2:]) & (taken[:, 2:] > box[:2])).all(axis=1).sum()
                # A label past the left side would cover the numbers of the axis
                choices.append((covered + (box[0] < ax.bbox.x0), label, box))
        best = min(range(len(choices)), key=lambda i: choices[i][0])
        taken = np.vstack([taken, choices[best][2]])
        for i, (_, label, _) in enumerate(choices):
            if i != best:
                label.remove()


def _show_dither(ax, dither, name, config, bad_pixel_map):
    """Draw the aperture of one target at each position of a dither, numbered in order, with any bad pixels."""
    ink, muted, radius = '#1f1f1e', '#6b6a66', config['aperture']['radius_pixels']
    places = [next(target for target in position['targets'] if target['gaia_id'] == dither['target_followed'])
              for position in dither['positions']]
    x, y = (np.array([place[axis] for place in places]) for axis in 'xy')
    middle, half = [(axis.min() + axis.max()) / 2 for axis in (x, y)], max(np.ptp(x), np.ptp(y)) / 2 + 2.5 * radius
    ax.set_facecolor('#f6f5f2')
    ax.imshow(np.where(bad_pixel_map, 1, np.nan), origin='lower', cmap='gray', vmin=0, vmax=2,
              interpolation='nearest', zorder=2)
    ax.plot(x, y, color=muted, linewidth=0.8, linestyle=':', zorder=3)
    for number, place in enumerate(places, 1):
        colour = TARGET_STYLES[place['status']][0]
        ax.add_patch(Circle((place['x'], place['y']), radius, facecolor='white', edgecolor=colour, linewidth=1.5,
                            zorder=1))
        ax.add_patch(Circle((place['x'], place['y']), radius, fill=False, edgecolor=colour, linewidth=1.5, zorder=4))
        ax.text(place['x'], place['y'], str(number), ha='center', va='center', fontsize=9, color=ink, zorder=5,
                path_effects=[patheffects.withStroke(linewidth=2.5, foreground='white')])
    ax.set(xlim=(middle[0] - half, middle[0] + half), ylim=(middle[1] - half, middle[1] + half), aspect='equal',
           xlabel='Detector X (pixels)')
    ax.spines[:].set_color(muted)
    ax.tick_params(colors=muted)
    ax.set_title(f"Apertures of {name}", loc='left', fontsize=11, color=ink)
