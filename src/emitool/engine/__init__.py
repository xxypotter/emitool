"""Layer 1: the engine library.

Rules (design Section 2): numpy in / numpy out with typed domain objects at the boundary;
no file I/O, no plotting, no CLI imports anywhere under this package. Deterministic given
its inputs so that it is unit-testable against closed-form references and safe for an
agent to drive through the case file.
"""
