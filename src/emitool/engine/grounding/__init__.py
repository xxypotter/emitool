"""Conductive coupling / grounding (design Section 4.4).

``greens``  uniform and two-layer image-series Green's functions, finite line-source closed form
``mom``     pulse-basis method of moments: equipotential (low-frequency) and frequency-domain solves
``ieee80``  IEEE Std 80 closed forms (Sverak, Schwarz, Km/Ki/Ks, mesh and step voltages)
``fields``  surface potential grids, touch and step extraction, profiles
``surface`` grade-level fast path for layered soils (tabulated kernel remainder), method switch
``kernels`` compiled (numba) counterparts of the Green's functions and the grade-level table
"""
