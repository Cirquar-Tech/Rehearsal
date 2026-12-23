# Copyright 2026 Cirquar Technologies
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Binary WM messages. Preserve tensor types, tuples and scalar/empty shapes.

A bounded JSON tree describes the arrays; raw contiguous data follows in traversal
order. The receiver accepts only numeric arrays and never imports remote types.
"""

from __future__ import annotations

import json
import math
import struct
from typing import Any

import numpy as np
import torch

CONTENT_TYPE = "application/x-rehearsal-wm-v1"
_HEADER = struct.Struct("<4sI")
_MAGIC = b"RWM1"
_MAX_HEADER = 8 << 20
_DTYPES = {
    np.dtype(name).str: np.dtype(name)
    for name in (
        "bool",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
        "int8",
        "int16",
        "int32",
        "int64",
        "float16",
        "float32",
        "float64",
    )
}


def encode(value: Any) -> bytes:
    return b"".join(prepare(value))


def prepare(value: Any) -> tuple[bytes | memoryview, ...]:
    """Borrow contiguous arrays until the client has reserved its byte budget."""
    arrays = []

    def pack(item):
        if isinstance(item, dict):
            if not all(isinstance(key, str) for key in item):
                raise TypeError("WM mappings need string keys.")
            return {key: pack(val) for key, val in item.items()}
        if isinstance(item, (list, tuple)):
            return [
                "list" if isinstance(item, list) else "tuple",
                [pack(x) for x in item],
            ]
        if isinstance(item, np.generic):
            return item.item()
        if isinstance(item, (np.ndarray, torch.Tensor)):
            kind = "array"
            if isinstance(item, torch.Tensor):
                kind = "tensor"
                item = item.detach().cpu()
                if item.dtype == torch.bfloat16:
                    kind = "bf16"
                    item = item.view(torch.uint16)
                item = item.numpy()
            if item.dtype.str not in _DTYPES:
                raise TypeError(f"Unsupported WM dtype {item.dtype}.")
            if not item.flags.c_contiguous:
                item = item.copy(order="C")
            arrays.append(memoryview(item.reshape(-1)).cast("B"))
            return [kind, item.dtype.str, item.shape]
        return item

    header = json.dumps(pack(value), separators=(",", ":"), allow_nan=False).encode()
    if len(header) > _MAX_HEADER:
        raise ValueError("WM metadata exceeds the header limit.")
    return (_HEADER.pack(_MAGIC, len(header)), header, *arrays)


def decode(body: bytes | bytearray) -> Any:
    if len(body) < _HEADER.size:
        raise ValueError("Missing WM header.")
    magic, length = _HEADER.unpack_from(body)
    pos = _HEADER.size + length
    if magic != _MAGIC or length > _MAX_HEADER or pos > len(body):
        raise ValueError("Invalid WM header.")
    tree = json.loads(body[_HEADER.size : pos])
    data = memoryview(body)

    def unpack(item):
        nonlocal pos
        if isinstance(item, dict):
            return {k: unpack(v) for k, v in item.items()}
        if not isinstance(item, list):
            return item
        if (
            len(item) == 2
            and item[0] in ("tuple", "list")
            and isinstance(item[1], list)
        ):
            values = [unpack(v) for v in item[1]]
            return tuple(values) if item[0] == "tuple" else values
        if len(item) != 3 or item[0] not in ("tensor", "array", "bf16"):
            raise ValueError("Invalid WM array descriptor.")
        kind, name, shape = item
        if (
            not isinstance(name, str)
            or name not in _DTYPES
            or not isinstance(shape, list)
            or len(shape) > 32
            or any(type(n) is not int or n < 0 or n > 2**31 - 1 for n in shape)
        ):
            raise ValueError("Invalid WM dtype or shape.")
        dtype = _DTYPES[name]
        if kind == "bf16" and dtype != np.dtype("uint16"):
            raise ValueError("Invalid bfloat16 storage.")
        count = math.prod(shape)
        end = pos + count * dtype.itemsize
        if end > len(data):
            raise ValueError("Truncated WM array.")
        # Each result owns just its array, never a view retaining the full batch.
        array = (
            np.frombuffer(data[pos:end], dtype=dtype, count=count).copy().reshape(shape)
        )
        pos = end
        if kind == "array":
            return array
        tensor = torch.from_numpy(array)
        return tensor.view(torch.bfloat16) if kind == "bf16" else tensor

    result = unpack(tree)
    if pos != len(body):
        raise ValueError("Trailing WM data.")
    return result
