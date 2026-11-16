"""The amortized pipeline's data: simulated stars drawn while the networks train, and the held-out sets (M10; lab
notebook A18).

Modules
-------
stream    simulated stars as tokens, in memory, through the same reading code as real files
checkpoints  one directory per trained head (score_models' layout): save, and rebuild from the directory alone
loader    worker processes that draw batches while the network trains; length buckets; the held-out convention
"""
