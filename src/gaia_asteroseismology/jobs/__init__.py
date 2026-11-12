"""The jobs layer: runs on a machine through autoslurm (design M5d, D3, D9). The only package that imports
autoslurm, and nothing in the package imports it.

Modules
-------
layout      where a run's files live, here and on the machine
snapshot    code snapshots: the exact tree a run uses
machine     the machine's roots through autoslurm; shipping and fetching files
bundles     a run as an autoslurm bundle
commands    ``gaia-seismo-jobs``: plan, submit, status, resubmit, fetch, figures
"""
