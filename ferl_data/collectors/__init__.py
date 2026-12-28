"""External data provider collectors."""

from .fred import collect_fred_series
from .gdelt import collect_gdelt_articles
from .world_bank import collect_world_bank_indicator
from .yahoo import collect_yahoo_history

__all__ = [
    "collect_fred_series",
    "collect_gdelt_articles",
    "collect_world_bank_indicator",
    "collect_yahoo_history",
]
