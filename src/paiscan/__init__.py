"""paiscan: external validation of open-weight Periapical Index (PAI) models on whole periapical radiographs.

Research and education use only. Not a medical device.
"""

__version__ = "1.0.0"

from .aggregate import AGGREGATORS, aggregate, p_disease  # noqa: E402
from .preprocess import NORMALIZATIONS, window_grid  # noqa: E402

__all__ = ["AGGREGATORS", "NORMALIZATIONS", "aggregate", "p_disease", "window_grid", "__version__"]
