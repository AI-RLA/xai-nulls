"""xai-nulls — null-family baselines and prior-corrected scoring for XAI evaluation.

Four things, in the order you should use them:

    nulls.family(...)            build the content-free comparison set
    nulls.image_family(...)      maps that read the image but not the model; the correction
                                 cannot zero these, so they keep the corrected test honest
    admissibility.admissible(...) ask whether a metric can rank at all on your data
    correction.corrected_scores(...)
    correction.quantus_corrected_scores(...)
                                 score localisation (any metric, or a Quantus localisation metric)
                                 so a spatial prior gets zero by construction; correction.delta is
                                 the closed form for off-annotation mass

See each module's docstring for why each piece is built the way it is; the measurements are in the
paper.
"""
from . import admissibility, correction, nulls  # noqa: F401

__all__ = ["nulls", "correction", "admissibility"]
__version__ = "0.1.0"
