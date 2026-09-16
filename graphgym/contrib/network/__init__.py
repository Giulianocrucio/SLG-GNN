"""Register only the network architectures used by the thesis."""

from . import gcn_slg_gcn  # noqa: F401
from . import slg2_counting_models  # noqa: F401
from . import slg2_benchmark_counting_models  # noqa: F401
from . import slg_sgc  # noqa: F401

__all__ = [
    "gcn_slg_gcn",
    "slg2_counting_models",
    "slg2_benchmark_counting_models",
    "slg_sgc",
]
