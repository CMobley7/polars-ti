"""Polars Time Segmented Value (WB_TSV)."""

from collections import defaultdict
from functools import lru_cache
from inspect import getattr_static

import polars as pl
import polars.selectors as cs

from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.utils._validate import v_expr
from polars_ti.utils._volume import _INTEGRAL, change_product_bound

_DType = type[pl.DataType] | pl.DataType
_DeclarationRoute = tuple[pl.DataType, tuple[_DType, ...], tuple[_DType, ...]]
_MRO = vars(type)["__mro__"].__get__
_CLASS_DICT = vars(type)["__dict__"].__get__
_MISSING = object()
_UNCERTAIN = object()
_NATIVE_HANDLE = type(pl.col("__wb_tsv_handle__")._pyexpr)


def _lookup_slot(cls: type, name: str) -> object:
    """Read a type-level slot without comparing or hashing any caller-owned key."""
    for ancestor in _MRO(cls):
        namespace = _CLASS_DICT(ancestor)
        if ancestor is pl.Expr or ancestor is object:
            if name in namespace:
                return namespace[name]
            continue
        matched = False
        found = _MISSING
        for key, item in namespace.items():
            if type(key) is not str:
                return _UNCERTAIN
            if key == name:
                matched = True
                found = item
        if matched:
            return found
    return _MISSING


def _eligible_operands(price: pl.Expr, amount: pl.Expr) -> bool:
    """Certify the lookup relevant to the original difference and multiplication."""
    ordinary_access = getattr_static(pl.Expr, "__getattribute__")
    handle_slot = getattr_static(pl.Expr, "_pyexpr")
    for operand in (price, amount):
        cls = type(operand)
        # v_expr also accepts objects that report Expr through __class__.
        if not any(ancestor is pl.Expr for ancestor in _MRO(cls)):
            return False
        if _lookup_slot(cls, "__getattribute__") is not ordinary_access:
            return False
        if _lookup_slot(cls, "_pyexpr") is not handle_slot:
            return False
        storage = _CLASS_DICT(pl.Expr)["__dict__"].__get__(operand, pl.Expr)
        handle = _MISSING
        for key, value in dict.items(storage):
            if type(key) is not str or (operand is price and key == "diff"):
                return False
            if key == "_pyexpr":
                handle = value
        if type(handle) is not _NATIVE_HANDLE:
            return False
    return _lookup_slot(type(price), "diff") is getattr_static(pl.Expr, "diff") and _lookup_slot(
        type(amount), "__mul__"
    ) is getattr_static(pl.Expr, "__mul__")


def _column_name(operand: pl.Expr) -> str | None:
    """Inspect a reference without invoking caller metadata or applying renamers."""
    root = pl.Expr.meta.__get__(operand).undo_aliases().meta
    return root.root_names()[0] if root.is_column() else None


def _rolling_with_daily_sign(price: pl.Expr, volume: pl.Expr, length: int, drift: int) -> pl.Expr:
    """Build the historical operation without prebinding the second diff lookup."""
    daily = price.diff(1)
    sign = pl.when(daily > 0).then(1).when(daily < 0).then(-1).otherwise(0)
    signed_volume = volume * sign.abs()
    terms = signed_volume * price.diff(drift)
    return terms.rolling_sum(window_size=length, min_samples=length)


def _historical_dtype(price: _DType, volume: _DType, length: int, drift: int) -> pl.DataType:
    """Type the original raw graph on independent name and dtype declarations."""
    raw = _rolling_with_daily_sign(pl.col("price"), pl.col("volume"), length, drift)
    return pl.dtype_of(raw).collect_dtype({"price": price, "volume": volume})


@lru_cache(maxsize=128)
def _declaration_routes(length: int, signal: int, mode: str, drift: int) -> tuple[_DeclarationRoute, ...]:
    """Group price declarations with identical admitted volume types and carriers."""
    grouped: dict[tuple[pl.DataType, tuple[_DType, ...]], list[_DType]] = defaultdict(list)
    signal_factor = signal + 1 if mode == "sma" else 2
    for price in _INTEGRAL:
        by_carrier: dict[pl.DataType, list[_DType]] = defaultdict(list)
        for volume in _INTEGRAL:
            product = change_product_bound(price, volume)
            total = length * product
            if (length + 1) * product > 2**63 - 1 or signal_factor * total > 2**53:
                continue
            carrier = _historical_dtype(price, volume, length, drift)
            maximum = 2**31 - 1 if carrier == pl.Int32 else 2**63 - 1
            if carrier in (pl.Int32, pl.Int64) and total <= maximum:
                by_carrier[carrier].append(volume)
        for carrier, volumes in by_carrier.items():
            grouped[carrier, tuple(volumes)].append(price)
    return tuple((carrier, tuple(prices), volumes) for (carrier, volumes), prices in grouped.items())


def _typed_null(
    price_name: str, volume_name: str, routes: tuple[_DeclarationRoute, ...], *, for_binding: bool = False
) -> pl.Expr:
    """Resolve a Null fallback or an admitted carrier from the full declared schema."""
    markers = []
    for carrier, prices, volumes in routes:
        volume = cs.by_name(volume_name, require_all=False) & cs.by_dtype(*volumes)
        match = volume.cast(pl.Float64 if for_binding else carrier)
        volume_type = pl.dtype_of(pl.coalesce(match, pl.lit(None)))
        price = cs.by_name(price_name, require_all=False) & cs.by_dtype(*prices)
        markers.append(price.cast(volume_type))
    return pl.lit(None).cast(pl.dtype_of(pl.coalesce(*markers, pl.lit(None))))


def wb_tsv(
    close: IntoExpr,
    volume: IntoExpr,
    length: int = 18,
    signal: int = 10,
    mamode: str = "sma",
    drift: int = 1,
    offset: int = 0,
    *,
    talib: bool = True,
) -> list[PlExpr]:
    """Polars: Time Segmented Value (TSV)

    Compare price and volume over time segments.

    Args:
        close: Column name or Polars expression for close prices.
        volume: Column name or Polars expression for volume.
        length: Rolling raw TSV window.
        signal: Signal moving-average period.
        mamode: Signal moving-average type.
        drift: Price difference period.
        offset: Number of rows to shift each final field.
        talib: Use TA-Lib for the signal moving average when available. Default: True.

    Returns:
        The raw TSV, signal, and raw-to-signal ratio expressions.
    """
    from polars_ti.ma import ma
    from polars_ti.maps import Imports
    from polars_ti.utils import v_talib

    price, amount = v_expr(close), v_expr(volume)
    if price is None or amount is None:
        return None

    suffix = f"_{length}_{signal}"
    mode = mamode.lower() if type(mamode) is str else None
    routes: tuple[_DeclarationRoute, ...] = ()
    price_name: str | None = None
    volume_name: str | None = None
    if (
        mode in ("sma", "midpoint")
        and type(length) is int
        and 1 <= length <= 100_000
        and type(signal) is int
        and 1 <= signal <= 100_000
        and type(drift) is int
        and -(2**31) <= drift < 2**31
        and _eligible_operands(price, amount)
    ):
        price_name, volume_name = _column_name(price), _column_name(amount)

    if mode is not None and price_name is not None and volume_name is not None:
        routes = _declaration_routes(length, signal, mode, drift)
        if routes:
            price = pl.when(pl.lit(True)).then(price).otherwise(_typed_null(price_name, volume_name, routes))

    raw = _rolling_with_daily_sign(price, amount, length, drift)
    signal_source = raw
    use_talib = Imports["talib"] and v_talib(talib)
    if (
        price_name is not None
        and volume_name is not None
        and routes
        and mode == "midpoint"
        and signal > 1
        and use_talib
    ):
        # Keep the roll integral. Only the exact completed sum crosses into binary64.
        marker = _typed_null(price_name, volume_name, routes, for_binding=True)
        signal_source = pl.when(pl.lit(True)).then(raw).otherwise(marker)
    average = ma(name=mamode, source=signal_source, length=signal, talib=talib)
    ratio = raw / average
    if offset != 0:
        raw = raw.shift(offset)
        average = average.shift(offset)
        ratio = ratio.shift(offset)
    return [raw.alias(f"TSV{suffix}"), average.alias(f"TSVs{suffix}"), ratio.alias(f"TSVr{suffix}")]
