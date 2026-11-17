"""The amortized pipeline's data: simulated stars drawn while the networks train, and the held-out sets (M10; lab
notebook A18).

Modules
-------
stream    simulated stars as tokens, in memory, through the same reading code as real files
checkpoints  one directory per trained head (score_models' layout): save, and rebuild from the directory alone
prior_shapes  the training prior's shape at its edges: a box against super-Gaussian shoulders (study 29)
exact     the exact likelihood at the head's draws, the training prior's density, the importance weights (M10.4h)
loader    worker processes that draw batches while the network trains; length buckets; the held-out convention
"""
