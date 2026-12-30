"""Backend-independent scalar types and NumPy-compatible promotion rules."""

from __future__ import annotations

from enum import StrEnum
from typing import Any


class DType(StrEnum):
    """Portable dtype names; backend libraries translate them at their edge."""

    bool = "bool"
    uint8 = "uint8"
    uint16 = "uint16"
    uint32 = "uint32"
    uint64 = "uint64"
    int8 = "int8"
    int16 = "int16"
    int32 = "int32"
    int64 = "int64"
    float16 = "float16"
    float32 = "float32"
    float64 = "float64"

    @property
    def floating(self) -> bool:
        """Whether this type supports differentiation.

        Returns
        -------
        bool
            True for float16, float32, and float64; False for integer and
            boolean types.
        """
        return self.value.startswith("float")


def as_dtype(value: Any) -> DType:
    """Normalize a portable name or a library dtype without importing it.

    Parameters
    ----------
    value : object
        Portable name, Python scalar type, or supported library dtype.

    Returns
    -------
    DType
        Portable scalar type corresponding to the input metadata.

    Raises
    ------
    TypeError
        If the supplied type name is not represented by DType.

    Notes
    -----
    Normalization reads public dtype names without importing an array
    library. Builtin float, int, and bool map to float64, int64, and bool.
    This describes explicit dtype requests, not Tensor's float32 default
    for ordinary Python input values.

    Examples
    --------
    >>> as_dtype("float32") is DType.float32
    True
    >>> as_dtype(float) is DType.float64
    True
    """
    if isinstance(value, DType):
        return value

    aliases: dict[type, str] = {float: "float64", int: "int64", bool: "bool"}
    name = aliases.get(value) if isinstance(value, type) else None
    name = name or getattr(value, "name", None)
    name = name or getattr(value, "__name__", str(value)).split(".")[-1]

    try:
        return DType(name)
    except ValueError as error:
        raise TypeError(f"Unsupported dtype: {value!r}") from error


def promote(left: Any, right: Any) -> DType:
    """Promote strong tensor operands consistently across implementations.

    Parameters
    ----------
    left : object
        Portable name or supported library dtype to promote.
    right : object
        Portable name or supported library dtype to promote.

    Returns
    -------
    DType
        Common scalar type following strong dtype promotion rules.

    Raises
    ------
    TypeError
        If either operand is not a supported dtype.

    Notes
    -----
    Both inputs are strong dtype requests: neither is treated as a weak
    Python scalar. Mixed signed/unsigned integers may need a wider signed
    type; combinations beyond int64 use float64. Integer-to-float promotion
    chooses a floating width compatible with NumPy's dtype rules, which
    does not guarantee exact representation of every large integer.

    Examples
    --------
    >>> promote("int8", "uint8") is DType.int16
    True
    >>> promote("float32", "int32") is DType.float64
    True
    """
    left, right = as_dtype(left), as_dtype(right)

    if left == right or right == DType.bool:
        return left

    if left == DType.bool:
        return right

    floats: list[DType] = [kind for kind in (left, right) if kind.floating]
    integers: list[DType] = [
        kind for kind in (left, right) if not kind.floating
    ]

    if floats:
        bits = max(int(kind.value[5:]) for kind in floats)

        if integers:
            integer_bits = max(
                int(kind.value.lstrip("uint")) for kind in integers
            )
            required = (
                16 if integer_bits <= 8 else 32 if integer_bits <= 16 else 64
            )
            bits = max(bits, required)

        return DType(f"float{bits}")

    unsigned = [kind for kind in (left, right) if kind.startswith("uint")]
    signed = [kind for kind in (left, right) if kind.startswith("int")]

    if not signed:
        bits = max(int(kind.value[4:]) for kind in unsigned)
        return DType(f"uint{bits}")

    bits = max(int(kind.value[3:]) for kind in signed)

    if unsigned:
        required = max(int(kind.value[4:]) for kind in unsigned) + 1
        bits = max(bits, required)

    for width in (8, 16, 32, 64):
        if width >= bits:
            return DType(f"int{width}")

    return DType.float64
