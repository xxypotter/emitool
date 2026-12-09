# Third-party notices

EMI Tool's own code and documentation are under the MIT License (`LICENSE`). The package also
ships one piece of third-party material, and some examples and tests reproduce published data.
Both are listed here.

## Hankel transform digital linear filters (bundled data)

File: `src/emitool/engine/soil/data/hankel_filters.json`

Source: libdlf 0.3.0, https://github.com/emsig/libdlf (The emsig community). The base and weight
arrays of six filters were exported from libdlf's filter files by
`emitool.engine.soil.filters.export_from_libdlf` and stored in one JSON file together with the
SHA-256 of each source file. Change made: the format only (libdlf `.npz` files to one JSON file);
the numbers are unchanged (float64, no rounding), and only these six of libdlf's filters are
included. No libdlf code is included; libdlf is used at development time only (the `dev` extra)
to regenerate and check the file.

Each filter is licensed under the Creative Commons Attribution 4.0 International License
(CC BY 4.0, https://creativecommons.org/licenses/by/4.0/), as stated in libdlf:

| Filters in the file | Copyright, as stated in libdlf | Source |
|---|---|---|
| `gupt_61_1997`, `gupt_120_1997` (J0); `gupt_47_1997`, `gupt_140_1997` (J1) | Copyright 1997 D. Guptasarma and B. Singh | Guptasarma, D. and B. Singh, 1997, New digital linear filters for Hankel J0 and J1 transforms, Geophysical Prospecting 45(5), 745-762, doi:10.1046/j.1365-2478.1997.500292.x |
| `anderson_801_1982` (J0, J1) | Copyright 1982 Walter L. Anderson | Anderson, W. L., 1982, Fast Hankel transforms using related and lagged convolutions, ACM Transactions on Mathematical Software 8(4), 344-368, doi:10.1145/356012.356014; the original values are in its appendix, Algorithm 588 (same journal, 8(4), 369-370), doi:10.1145/356012.356015, and libdlf takes them from the code that accompanies Key (2012) |
| `key_201_2012` (J0, J1) | Copyright 2012 Kerry Key | Key, K., 2012, Is the fast Hankel transform faster than quadrature?, Geophysics 77(3), F21-F30, doi:10.1190/geo2011-0237.1 |

The libdlf software license, reproduced as distributed with libdlf 0.3.0:

```
License for libdlf and LibDLF.jl software packages.

Note the filter data values are separately licensed
under the CC-BY-4.0 License.

Copyright (c) 2021, emsig
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## Published data used in examples and tests

Some examples and benchmark tests reproduce numbers from published sources so that results can be
checked against them. Only the numeric values (facts) are reproduced, with the citation at the
place of use; no text, table layout or figure is copied, and these sources are not relicensed by
this project.

- `examples/soil_wenner_demo.toml` and `tests/benchmark/test_soil_benchmarks.py`: six Wenner
  readings and a two-layer interpretation from Dautbasic and Dujak (2022), an open-access
  article published under CC BY-NC-ND 3.0; the full citation and DOI are in the example header.
- `examples/soil_malagash_telford.toml` and the soil benchmarks: the Malagash, Nova Scotia
  sounding from Telford, Geldart and Sheriff, Applied Geophysics, 2nd edition (1990), as tabulated
  in course notes by M. Unsworth (2009); the citation is in the example header.
- `examples/ieee80_b1_grid.toml` and the grounding benchmarks: the inputs and published results
  of Example B.1 in Annex B of IEEE Std 80. IEEE Std 80 is a copyrighted standard; consult it for
  the example itself. The same files cite the grid resistance (2.67 ohm) and touch voltage
  (984.3 V) computed for this grid in EPRI TR-100622 as a numerical cross-check.
