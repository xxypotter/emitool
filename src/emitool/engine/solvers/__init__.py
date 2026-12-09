"""Placeholder for shared linear-solver wrappers, not used by any engine: the engines call
``numpy.linalg.solve`` directly for their dense systems, and the pipeline network solve uses it up
to 1500 nodes and ``scipy.sparse.linalg.spsolve`` above."""
