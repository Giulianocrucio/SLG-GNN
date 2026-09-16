# Thesis Networks

This directory contains only the custom network architectures used in the
thesis. The ordinary GCN baseline is provided by GraphGym itself and is
selected with `model.type: gnn`.

| Thesis model | Registered name | Implementation |
| --- | --- | --- |
| SLG SGC | `slg_sgc` | `slg_sgc.py` |
| GCN SLG GCN | `gcn_slg_gcn` | `gcn_slg_gcn.py` |
| L2 degree | `slg2_degree_deepset` | `slg2_counting_models.py` |
| SLG SGC+ | `slg2_static_sgc` | `slg2_counting_models.py` |

The degree and static models use thin benchmark registrations for ZINC, NCI1,
and ENZYMES in `slg2_benchmark_counting_models.py`. Those wrappers preserve
the architecture while allowing the benchmark-facing names recorded by the
thesis configurations:

- `slg2_benchmark_degree_deepset`
- `slg2_benchmark_static_sgc`

`graphgym.contrib.network` imports these modules explicitly. Adding a Python
file here does not register it automatically; a new thesis model must be
added deliberately to `__init__.py` and `run/configs/grid/models.yaml`.

