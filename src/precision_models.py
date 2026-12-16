"""
The models that can score a detector position. Choose one with precision.model in an instrument
profile, or --precision on the command line:

mphot        Noise calculated by mphot for the target and each comparison star. Any instrument.
             This is the usual choice, including for SPIRIT.
ranking      Prefers positions with the brightest comparison stars. Any instrument, and needs no
             details of the telescope or camera, but does not predict the precision.
spirit_tree  Decision tree trained on SPIRIT observations. Only valid for SPIRIT, and only kept to
             compare with mphot.

A model is prepared for a target once, then scores each position from the comparison stars that
can be used there. Lower scores are better.
"""
import logging

import numpy as np
import pandas as pd

from noise_model import MphotNoise, ensemble_noise
from precision_prediction import convert_j_to_zyj, prediction_from_DT
from utils import to_float

logger = logging.getLogger(__name__)


class SpiritTree:
    """Decision tree trained on SPIRIT observations."""

    name = 'spirit_tree'
    predicts_precision = True
    score_unit = 'precision'
    # The tree gives exactly the same precision over large areas, so only exact ties count
    tolerance = 0.0

    def __init__(self, target_zyj, target_teff):
        self.target_zyj = target_zyj
        self.target_teff = target_teff

    @classmethod
    def prepare(cls, target, comp_stars, config):
        """
        Set the model up for a target.

        Args:
            target: Dictionary from gaia_queries.get_target_properties
            comp_stars: Table of candidate comparison stars
            config: Configuration dictionary

        Returns:
            model, comp_stars: Model, and the comparison stars it can use. Selections passed to
                               score must be indices into this table.
        """
        if target['teff_val'] is None:
            raise ValueError("Target star has no effective temperature — cannot run Decision Tree prediction.")
        return cls(to_float(convert_j_to_zyj(target['mag'], config)), target['teff_val']), comp_stars

    def score(self, selection):
        """
        Score a position.

        Args:
            selection: Dictionary from select_comparison_stars, with at least one star

        Returns:
            Dictionary with score and precision (None if the model does not predict it)
        """
        features = pd.DataFrame({
            'Comp stars': [selection['n_valid']],
            'zYJ mag': [self.target_zyj],
            'Combined mag': [to_float(selection['combined_mag'])],
            'Teff': [self.target_teff]
        })
        precision = to_float(prediction_from_DT(features))
        return {'score': precision, 'precision': precision}

    def details(self, selection):
        """Extra results to save for the chosen position."""
        return {}


class Ranking:
    """Ranks positions by the combined brightness of the comparison stars."""

    name = 'ranking'
    predicts_precision = False
    score_unit = 'mag'
    # Positions with nearly equal scores are equally good, so the safest of them is chosen
    tolerance = 0.01

    @classmethod
    def prepare(cls, target, comp_stars, config):
        """As for SpiritTree.prepare."""
        return cls(), comp_stars

    def score(self, selection):
        """As for SpiritTree.score."""
        return {'score': to_float(selection['combined_mag']), 'precision': None}

    def details(self, selection):
        """Extra results to save for the chosen position."""
        return {}


class Mphot:
    """Noise of the target and comparison stars, calculated by mphot."""

    name = 'mphot'
    predicts_precision = True
    score_unit = 'precision'
    relative_tolerance = 0.01

    def __init__(self, target_noise, target_budget, rates, noises, exposure_time, bin_minutes):
        """
        Args:
            target_noise: Fractional noise of the target in one time bin
            target_budget: Dictionary of the sources of target_noise
            rates: Electrons per second from each comparison star
            noises: Fractional noise of each comparison star in one time bin
            exposure_time: Exposure time (s)
            bin_minutes: Length of the time bin (minutes)
        """
        self.target_noise, self.target_budget = target_noise, target_budget
        self.rates, self.noises = rates, noises
        self.exposure_time, self.bin_minutes = exposure_time, bin_minutes
        # The target's own noise is the same everywhere, so this is a limit on the difference in
        # precision that is worth moving the target closer to bad pixels for
        self.tolerance = self.relative_tolerance * target_noise

    @classmethod
    def prepare(cls, target, comp_stars, config):
        """As for SpiritTree.prepare. Comparison stars that would saturate are left out."""
        noise_model = MphotNoise(config)
        target_rate = float(noise_model.rates([target['mag']], [target['teff_val']])[0])
        target_budget, components = noise_model.star(target_rate)
        exposure_time = float(components['t [s]'])
        if not np.isfinite([target_rate, exposure_time, target_budget['All']]).all():
            raise ValueError("mphot could not calculate the noise of the target with these settings")

        fill = exposure_time / noise_model.saturation_time(target_rate)
        logger.info(f"Exposure time: {exposure_time:.3g} s, filling the target's brightest pixel to {fill:.0%}")
        if fill >= 1:
            logger.warning(f"The target will saturate in a {exposure_time:.3g} s exposure, so its precision will be "
                           f"worse than predicted. Use a shorter exposure, or defocus.")

        rates = noise_model.rates(comp_stars['mag'], comp_stars['teff_val']) if len(comp_stars) else np.array([])
        unsaturated = exposure_time < noise_model.saturation_time(rates)
        if not unsaturated.all():
            logger.info(f"Comparison stars that would saturate: {np.sum(~unsaturated)}")
        comp_stars, rates = comp_stars[unsaturated], rates[unsaturated]
        noises = noise_model.other_stars(rates, target_rate, target_budget)
        return cls(float(target_budget['All']), {key: float(value) for key, value in target_budget.items()},
                   rates, noises, exposure_time, float(noise_model.exposure['bin_minutes'])), comp_stars

    def comparison_noise(self, selection):
        """Fractional noise of the comparison stars together."""
        stars = np.asarray(selection['selected_stars'], dtype=int)
        return float(ensemble_noise(self.rates[stars], self.noises[stars]))

    def score(self, selection):
        """As for SpiritTree.score."""
        precision = float(np.hypot(self.target_noise, self.comparison_noise(selection)))
        return {'score': precision, 'precision': precision}

    def details(self, selection):
        """Extra results to save for the chosen position."""
        budget = {key.lower().replace(' ', '_'): value for key, value in self.target_budget.items() if key != 'All'}
        budget['comparison_stars'] = self.comparison_noise(selection)
        return {'exposure_time_s': self.exposure_time, 'bin_minutes': self.bin_minutes, 'noise_budget': budget}


MODELS = {model.name: model for model in (SpiritTree, Ranking, Mphot)}


def prepare_model(target, comp_stars, config):
    """
    Set up the precision model chosen in the configuration for a target.

    Args and returns: As for SpiritTree.prepare
    """
    return MODELS[config['precision_model']].prepare(target, comp_stars, config)


def describe_score(result):
    """Describe a result's predicted precision, or its score if the model does not predict precision."""
    if result.get('precision') is not None:
        minutes = result.get('bin_minutes')
        return f"Precision: {result['precision']:.6f}" + (f" in {minutes:g} min" if minutes else '')
    return f"Comparison stars' combined magnitude: {result['combined_mag']:.3f}"
