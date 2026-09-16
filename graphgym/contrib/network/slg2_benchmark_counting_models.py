"""SLG2 degree-counting models for ENZYMES, NCI1, and ZINC.

These registrations keep the real-dataset experiments separate from the
synthetic substructure-counting runs while reusing the theory-aligned model
implementations. Dataset encoders, the classification/regression head, loss,
and metric are selected by the corresponding YAML configuration.
"""

from graphgym.contrib.network.slg2_counting_models import (
    SLG2DegreeDeepSet,
    SLG2StaticSGC,
)
from graphgym.register import register_network


class SLG2BenchmarkDegreeDeepSet(SLG2DegreeDeepSet):
    """Degree-multiset DeepSet for real graph benchmark tasks."""


class SLG2BenchmarkStaticSGC(SLG2StaticSGC):
    """Fixed SLG2 diffusion model for real graph benchmark tasks."""


register_network(
    "slg2_benchmark_degree_deepset", SLG2BenchmarkDegreeDeepSet
)
register_network("slg2_benchmark_static_sgc", SLG2BenchmarkStaticSGC)
