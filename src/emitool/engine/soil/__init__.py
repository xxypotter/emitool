"""Layered-earth soil resistivity inversion (design Section 4.1).

``forward``  Pekeris/Sunde resistivity-transform recursion and digital-filter Hankel forward model
``filters``  Hankel J0/J1 digital linear filter tables (loaded from data, with provenance)
``twolayer`` Sunde / IEEE Std 81 two-layer image series, the closed-form reference
``invert``   log-domain least-squares (TRF/LM), multistart, Dar Zarrouk, uncertainties, BIC, Occam
"""
