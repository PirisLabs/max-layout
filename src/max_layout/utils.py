"""Small parsing and sweep helpers."""

from __future__ import annotations

from typing import Any
from decimal import Decimal
import math
import json
import re



def numeric_list(value: Any) -> list[float]:
    import numpy as np
    if isinstance(value,(list,tuple,np.ndarray)):return [float(v) for v in value]
    return [float(token.strip()) for token in re.split(r"[,;\s]+",str(value).strip()) if token.strip()]


def inclusive_sweep(start: float, stop: float, step: float) -> list[float]:
    """Include stop once, even when the last interval is shorter than step."""
    if not all(math.isfinite(float(v)) for v in (start, stop, step)):
        raise ValueError("Sweep bounds and step must be finite.")
    first, last, increment = (Decimal(str(v)) for v in (start, stop, step))
    if increment <= 0 or last < first:
        raise ValueError("Sweep stop must be >= start and step must be positive.")
    if last - first > 100000 * increment:
        raise ValueError("Sweep exceeds 100,000 intervals.")
    count = int((last - first) // increment)
    values = [float(first + i * increment) for i in range(count + 1)]
    if values[-1] < float(last):
        values.append(float(last))
    return values


def compact_parameter_range(values: list[float], decimals: int = 3) -> str:
    """Format one value or a compact min-max range without leading zeroes."""
    def one(value: float) -> str:
        result=f"{float(value):.{decimals}f}".rstrip("0").rstrip(".")
        if result.startswith("0."):result=result[1:]
        if result.startswith("-0."):result="-."+result[3:]
        return result
    low=min(values);high=max(values)
    return one(low) if abs(high-low)<1e-12 else f"{one(low)}-{one(high)}"


def safe_json_copy(value: Any) -> Any:
    return json.loads(json.dumps(value))


def parse_sequence(text: str, count: int) -> list[float]:
    """Parse scalar, list, linspace, or start/step/stop array values.

    Accepted examples:
        1000
        1000, 1200, 1400
        [1000, 1200, 1400]
        1000 1200 1400
        1000; 1200; 1400
        (1000, 200, 1400)
        1000:200:1400
        linspace(1000, 1400)     # count is supplied by the component
        linspace(1000, 1400, 3)
        linspace(1000, 1400, N)  # N means the requested array count

    A trailing micrometre unit (um, µm, or μm) is accepted on each number.
    """
    if count <= 0:
        return []

    source = str(text).strip()
    if not source:
        return [0.0] * count

    # Normalize characters commonly introduced by copy/paste from documents.
    source = (
        source.replace("−", "-")
        .replace("–", "-")
        .replace("—", "-")
        .replace("，", ",")
        .replace("；", ";")
    )

    number_pattern = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"

    def parse_number(token: str) -> float:
        cleaned = token.strip()
        cleaned = re.sub(r"\s*(?:u[mM]|µ[mM]|μ[mM])\s*$", "", cleaned)
        if not cleaned:
            raise ValueError("An empty value was found in the array entry.")
        if not re.fullmatch(number_pattern, cleaned):
            raise ValueError(
                f"'{token.strip()}' is not a valid number. "
                "Use entries such as 10, 10.5, -2, or 1e-3."
            )
        try:
            return float(cleaned)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Could not convert '{token.strip()}' to a number.") from exc

    def split_values(value_text: str) -> list[float]:
        body = value_text.strip()
        if not body:
            return []
        # Commas and semicolons are explicit separators. When neither is
        # present, whitespace may be used to paste a column from a spreadsheet.
        if "," in body or ";" in body:
            raw_tokens = re.split(r"[;,]", body)
        else:
            raw_tokens = re.split(r"\s+", body)
        tokens = [token for token in raw_tokens if token.strip()]
        return [parse_number(token) for token in tokens]

    linspace_match = re.fullmatch(
        rf"linspace\s*\(\s*({number_pattern})\s*[,;]\s*({number_pattern})"
        rf"(?:\s*[,;]\s*(\d+|N))?\s*\)",
        source,
        re.I,
    )
    if linspace_match:
        start = parse_number(linspace_match.group(1))
        stop = parse_number(linspace_match.group(2))
        count_token = linspace_match.group(3)
        n = count if count_token is None or count_token.upper() == "N" else int(count_token)
        if n <= 0:
            raise ValueError("linspace count must be greater than zero.")
        if n not in (1, count):
            raise ValueError(f"Expected one or {count} values, received {n}.")
        values = [start] if n == 1 else [
            start + (stop - start) * i / (n - 1) for i in range(n - 1)
        ] + [stop]
    elif source.startswith("[") and source.endswith("]"):
        values = split_values(source[1:-1])
    elif source.startswith("(") and source.endswith(")"):
        parts = split_values(source[1:-1])
        if len(parts) != 3:
            raise ValueError("Parenthesized sweep must be (start, step, stop).")
        start, step, stop = parts
        if step == 0:
            raise ValueError("Sweep step cannot be zero.")
        if (stop - start) * step < 0:
            raise ValueError("Sweep step points away from the stop value.")
        values = []
        value = start
        comparator = (
            (lambda current: current <= stop + 1e-12)
            if step > 0
            else (lambda current: current >= stop - 1e-12)
        )
        # Safety limit prevents accidental infinite or enormous sweeps.
        while comparator(value):
            values.append(float(value))
            if len(values) > 100000:
                raise ValueError("Sweep generates more than 100,000 values.")
            value += step
    elif source.count(":") == 2:
        parts = [parse_number(token) for token in source.split(":")]
        start, step, stop = parts
        if step == 0:
            raise ValueError("Sweep step cannot be zero.")
        if (stop - start) * step < 0:
            raise ValueError("Sweep step points away from the stop value.")
        values = []
        value = start
        comparator = (
            (lambda current: current <= stop + 1e-12)
            if step > 0
            else (lambda current: current >= stop - 1e-12)
        )
        while comparator(value):
            values.append(float(value))
            if len(values) > 100000:
                raise ValueError("Sweep generates more than 100,000 values.")
            value += step
    else:
        values = split_values(source)

    if not values:
        raise ValueError("No numeric array values were found.")
    if len(values) == 1:
        return values * count
    if len(values) != count:
        raise ValueError(
            f"Expected {count} values, but received {len(values)}. "
            "Use one value to repeat it, or provide exactly one value per array position."
        )
    return [float(value) for value in values]
