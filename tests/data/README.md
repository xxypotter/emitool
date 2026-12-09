# tests/data

Shared fixtures that are safe to commit (published numeric values only; no proprietary tables).

`private/` is git-ignored and holds the user's own material, which never enters the repository:

- `private/f05/*.F05`      sample input decks for the round-trip tests (Phase 4)
- `private/soil_oracle.toml`  one sounding plus a reference layer model and apparent
  resistivities that the user types in from their own runs (format documented in
  `tests/oracle/test_soil_oracle.py`)
- `private/grounding_oracle_*.toml`  grounding cases with reference GPR and observation potentials
  that the user types in from their own runs (format documented in
  `tests/oracle/test_grounding_oracle.py`)
