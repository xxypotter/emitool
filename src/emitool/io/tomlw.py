"""Minimal TOML writer for case dictionaries.

The standard library only reads TOML (``tomllib``). This writer covers what case files need and
keeps the output readable: scalars and lists first, small flat dictionaries nested inside a table
as inline tables, everything else under its own ``[table]`` or ``[[array.of.tables]]`` header.
Numpy scalars and arrays are accepted (converted with ``tolist``); ``None`` values are dropped.
"""

from __future__ import annotations

import json
import math
import numbers
import re
from typing import Any

_BARE_KEY = re.compile(r"[A-Za-z0-9_-]+")
_INLINE_MAX_KEYS = 8


def _py(v: Any) -> Any:
    return v.tolist() if hasattr(v, "tolist") else v


def _key(k: Any) -> str:
    k = str(k)
    return k if _BARE_KEY.fullmatch(k) else json.dumps(k)


def _scalar(v: Any) -> str:
    v = _py(v)
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, numbers.Integral):
        return str(int(v))
    if isinstance(v, numbers.Real):
        f = float(v)
        if math.isnan(f):
            return "nan"
        if math.isinf(f):
            return "inf" if f > 0 else "-inf"
        return repr(f)
    return json.dumps(str(v))


def _is_flat(d: dict) -> bool:
    return all(not isinstance(_py(x), dict) and not (isinstance(_py(x), list) and any(isinstance(_py(y), dict) for y in _py(x))) for x in d.values())


def _inline(v: Any) -> str:
    v = _py(v)
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{_key(k)} = {_inline(x)}" for k, x in v.items() if x is not None) + " }"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_inline(x) for x in v) + "]"
    return _scalar(v)


def dump_toml(data: dict[str, Any], prefix: str = "") -> str:
    """Serialise ``data`` as TOML text. ``prefix`` is the dotted path of the table being written."""
    lines: list[str] = []
    tables: list[tuple[str, dict]] = []
    arrays: list[tuple[str, list]] = []
    for k, raw in data.items():
        v = _py(raw)
        if v is None:
            continue
        if isinstance(v, dict):
            if prefix and _is_flat(v) and len(v) <= _INLINE_MAX_KEYS:
                lines.append(f"{_key(k)} = {_inline(v)}")
            else:
                tables.append((_key(k), v))
        elif isinstance(v, (list, tuple)) and len(v) > 0 and all(isinstance(_py(i), dict) for i in v):
            arrays.append((_key(k), [_py(i) for i in v]))
        elif isinstance(v, (list, tuple)):
            lines.append(f"{_key(k)} = {_inline(v)}")
        else:
            lines.append(f"{_key(k)} = {_scalar(v)}")
    out = "\n".join(lines)
    for k, v in tables:
        name = f"{prefix}{k}"
        out += f"\n\n[{name}]\n" + dump_toml(v, prefix=name + ".")
    for k, items in arrays:
        name = f"{prefix}{k}"
        for item in items:
            out += f"\n\n[[{name}]]\n" + dump_toml(item, prefix=name + ".")
    body = out.strip("\n")
    return body + "\n" if not prefix else body
