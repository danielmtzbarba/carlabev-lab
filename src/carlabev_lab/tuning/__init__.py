"""Hyperparameter search on tuning seeds and the tuning split (Optuna).

The engine does not train anything itself: it is given a function that trains
one seed of one trial, so the search logic (sampling, pruning, seeds, storage)
is the same for every learner and can be tested on synthetic learning curves.
"""
