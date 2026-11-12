"""The jobs layer: runs on a machine through autoslurm (design M5d, D3, D9). The only package that imports
autoslurm, and nothing in the package imports it.

Modules
-------
layout      where a run's files live, here and on the machine
bundles     a run as an autoslurm bundle; its resource view
commands    ``gaia-seismo-jobs``: plan, submit, status, resubmit, fetch, figures
"""
