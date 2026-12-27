"""TA-Lib routes that must equal the native values, and proof for those left out."""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from functools import partial
from itertools import product

import numpy as np
import polars as pl
import pytest
from _talib_cases import CASES, candles, spike
from polars.testing import assert_frame_equal, assert_series_equal

import polars_ti as ti
from polars_ti.candles.ha import ha_apply
from polars_ti.maps import Imports
from polars_ti.utils import _price

pytestmark = pytest.mark.skipif(not Imports["talib"], reason="requires the genuine optional binding")

RELATIVE_TOLERANCE = 1e-9
# The size of a price decides its tolerance; the floor only covers rounding around
# zero and lies far below the smallest tick. Unitless results have fixed floors.
PRICE_FLOOR = 1e-15
RATIO_FLOOR = 1e-12
OSCILLATOR_FLOOR = 1e-10
LENGTHS = (4, 7, 14, 28, 56, 112, 224)


def _standardized_moment(prices: np.ndarray, order: int) -> float:
    """Return the sample skewness (order 3) or excess kurtosis (order 4) from exact sums."""
    exact = [Fraction(price) for price in prices.tolist()]
    count = len(exact)
    mean = sum(exact) / count
    second, moment = (sum((price - mean) ** power for price in exact) / count for power in (2, order))
    if order == 4:
        excess = moment / second**2 - 3
        return float(((count + 1) * excess + 6) * Fraction(count - 1, (count - 2) * (count - 3)))
    # Only the last root and quotient are rounded, so the error stays near 1e-16.
    square = moment**2 / second**3 * Fraction(count * (count - 1), (count - 2) ** 2)
    return math.copysign(math.sqrt(square), moment)


def _trend_correlation(prices: np.ndarray) -> float:
    """Return the correlation of prices with their position from exact sums."""
    exact = [Fraction(price) for price in prices.tolist()]
    mean = sum(exact) / len(exact)
    positions = [Fraction(2 * index - len(exact) + 1, 2) for index in range(len(exact))]
    covariance = sum(position * (price - mean) for position, price in zip(positions, exact))
    variance = sum(position**2 for position in positions) * sum((price - mean) ** 2 for price in exact)
    return math.copysign(math.sqrt(covariance**2 / variance), covariance) if variance else 0.0


def _tolerance(value: float, floor: float) -> float:
    return RELATIVE_TOLERANCE * abs(value) + floor


def _accept_none(prices: np.ndarray, length: int, native: float, accelerated: float) -> bool:
    return False


def _accept_spike_residue(prices: np.ndarray, length: int, native: float, accelerated: float) -> bool:
    """Allow the rounding error of the largest price that the C running sums have held."""
    return abs(accelerated - native) <= HMA_RESIDUE * np.finfo(np.float64).eps * np.nanmax(np.abs(prices))


def _accept_more_exact(order: int, prices: np.ndarray, length: int, native: float, accelerated: float) -> bool:
    """Allow a rounding error of the native value where TA-Lib agrees with exact arithmetic."""
    window = prices[-length:]
    if window.min() == window.max():
        return order == 3 and math.isnan(native) and accelerated == 0.0
    exact = _standardized_moment(window, order)
    error = abs(accelerated - exact)
    return error <= _tolerance(exact, OSCILLATOR_FLOOR) and error < abs(native - exact)


# Largest HMA residue, in rounding units of the largest earlier price.
HMA_RESIDUE = 20


@dataclass(frozen=True)
class Route:
    """One accelerated indicator with its settings and the C functions it owns.

    ``accepts`` receives the prices up to one differing row, the length and both
    values. It is true only for a difference that the user has accepted.
    """

    build: Callable[..., pl.Expr]
    settings: tuple[dict[str, object], ...]
    functions: frozenset[str]
    floor: float = PRICE_FLOOR
    accepts: Callable[[np.ndarray, int, float, float], bool] = _accept_none


def _lengths(*defaults: int) -> tuple[dict[str, object], ...]:
    return tuple({"length": length} for length in (*defaults, 2, 3, *LENGTHS))


ROUTES = {
    "alma": Route(
        lambda **kw: ti.alma("close", **kw),
        (
            *_lengths(9),
            *({"sigma": s, "dist_offset": o} for s, o in product((4.0, 6.0, 8.0), (0.5, 0.75, 0.85))),
            {"length": 1},
            {"sigma": 0.01, "dist_offset": 0.0},
            {"dist_offset": 1.0, "offset": 3},
        ),
        frozenset({"ALMA"}),
    ),
    "cti": Route(
        lambda **kw: ti.cti("close", **kw),
        (*_lengths(12), {"length": 20, "offset": 3}),
        frozenset({"CTI"}),
        RATIO_FLOOR,
    ),
    "donchian": Route(
        lambda **kw: ti.donchian("high", "low", **kw),
        (
            {},
            *({"lower_length": length, "upper_length": length} for length in (2, *LENGTHS)),
            *({"lower_length": lo, "upper_length": hi} for lo, hi in ((7, 28), (28, 7), (14, 56), (112, 14))),
            {"offset": 2},
            {"offset": -2},
        ),
        frozenset({"MIN", "MAX"}),
    ),
    "ha": Route(
        lambda **kw: ti.ha("open", "high", "low", "close", **kw),
        ({}, {"offset": 2}, {"offset": -2}),
        frozenset({"HA"}),
    ),
    "hma": Route(
        lambda **kw: ti.hma("close", **kw),
        (*_lengths(10), {"length": 20, "offset": 3}),
        frozenset({"HMA"}),
        accepts=_accept_spike_residue,
    ),
    "ichimoku": Route(
        lambda **kw: ti.ichimoku("high", "low", "close", **kw),
        (
            {},
            *({"tenkan": s, "kijun": 2 * s, "senkou": 4 * s, "lookahead": False} for s in (4, 7, 14, 28, 56)),
            {"tenkan": 7, "kijun": 28, "senkou": 56, "forward": True},
            {"tenkan": 56, "kijun": 14, "senkou": 7, "lookahead": False, "forward": True},
            {"include_chikou": False, "offset": 2},
        ),
        frozenset({"MIDPRICE"}),
    ),
    "kurtosis": Route(
        lambda **kw: ti.kurtosis("close", **kw),
        (*({"length": length} for length in (30, *LENGTHS)), {"length": 5, "offset": 3}),
        frozenset({"KURTOSIS"}),
        OSCILLATOR_FLOOR,
        partial(_accept_more_exact, 4),
    ),
    "skew": Route(
        lambda **kw: ti.skew("close", **kw),
        (*({"length": length} for length in (30, 3, *LENGTHS)), {"length": 5, "offset": 3}),
        frozenset({"SKEW"}),
        OSCILLATOR_FLOOR,
        partial(_accept_more_exact, 3),
    ),
}
ROUTE_SETTINGS = [
    pytest.param(name, setting, id=f"{name}-{'-'.join(f'{k}={v}' for k, v in setting.items()) or 'default'}")
    for name, route in ROUTES.items()
    for setting in route.settings
]


def _fields(frame: pl.DataFrame) -> pl.DataFrame:
    """Expose every public output as one column."""
    return frame.unnest(frame.columns[0]) if isinstance(frame.dtypes[0], pl.Struct) else frame


def _mismatch(native: np.ndarray, accelerated: np.ndarray, floor: float) -> np.ndarray:
    """Return rows whose class (NaN or signed infinity) or finite value differs."""
    finite = np.isfinite(native) & np.isfinite(accelerated)
    same_class = (np.isnan(native) & np.isnan(accelerated)) | (native == accelerated) | finite
    with np.errstate(invalid="ignore"):
        far = np.abs(native - accelerated) > RELATIVE_TOLERANCE * np.abs(native) + floor
    return np.flatnonzero(~same_class | (finite & far))


def _assert_route_equals_native(indicator: str, setting: dict[str, object], frame: pl.DataFrame, label: str) -> None:
    """Compare both routes row by row; only differences the user accepted may remain."""
    route = ROUTES[indicator]
    native, accelerated = (_fields(frame.select(route.build(**setting, talib=talib))) for talib in (False, True))
    label = f"{indicator} {setting} on {label}"
    assert accelerated.schema == native.schema, label
    prices = frame["close"].cast(pl.Float64).to_numpy()
    for name in native.columns:
        left, right = native[name], accelerated[name]
        assert left.is_null().equals(right.is_null()), f"{label}: null rows of {name}"
        for row in _mismatch(left.to_numpy(), right.to_numpy(), route.floor).tolist():
            history = prices[: row + 1 - setting.get("offset", 0)]
            assert route.accepts(history, setting.get("length", 30), left[row], right[row]), (
                f"{label}: {name} row {row}: native {left[row]!r}, TA-Lib {right[row]!r}"
            )


@pytest.fixture(name="c_calls")
def record_c_calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record every TA-Lib function that runs."""
    import talib

    calls: list[str] = []

    def recorded(name: str) -> Callable[..., object]:
        function = getattr(talib, name)

        def run(*args: object, **kwargs: object) -> object:
            calls.append(name)
            return function(*args, **kwargs)

        return run

    for name in talib.get_functions():
        monkeypatch.setattr(talib, name, recorded(name))
    return calls


@pytest.mark.parametrize(("name", "setting"), ROUTE_SETTINGS)
def test_accelerated_route_equals_native(name: str, setting: dict[str, object]) -> None:
    for case, make in CASES.items():
        _assert_route_equals_native(name, setting, make(), case)


@pytest.mark.parametrize("name", ROUTES)
def test_random_gaps_leave_other_windows_untouched(name: str) -> None:
    random = np.random.default_rng(27)
    for seed in range(20):
        frame = candles(90, seed=seed)
        frame = frame.with_columns(
            pl.when(pl.Series(random.random(90) < 0.06)).then(None).otherwise(pl.col(column)).alias(column)
            for column in frame.columns
        )
        for setting in ROUTES[name].settings[:4]:
            _assert_route_equals_native(name, setting, frame, f"seed {seed}")


def _closes(prices: np.ndarray) -> pl.DataFrame:
    return pl.DataFrame({"close": prices})


def _both_routes(name: str, frame: pl.DataFrame, length: int) -> tuple[np.ndarray, np.ndarray]:
    build = ROUTES[name].build
    native, accelerated = (frame.select(build(length=length, talib=talib)).to_series() for talib in (False, True))
    return native.to_numpy(), accelerated.to_numpy()


@pytest.mark.parametrize("jump", [1e5, 1e6, 1e8])
@pytest.mark.parametrize(("price", "step"), [(100.0, 0.5), (1e-5, 5e-8)], ids=["usual price", "tiny price"])
def test_hma_keeps_only_the_rounding_error_of_an_extreme_bar(price: float, step: float, jump: float) -> None:
    limit = HMA_RESIDUE * np.finfo(np.float64).eps * jump
    largest = 0.0
    for seed, length in product(range(5), (2, 4, 10, 56)):
        frame = candles(1_000, price=price, step=step, seed=seed)
        spiked = pl.when(pl.int_range(pl.len()) == 100).then(pl.col("close") * jump).otherwise(pl.col("close"))
        native, accelerated = _both_routes("hma", frame.with_columns(spiked), length)
        with np.errstate(invalid="ignore"):
            relative = np.abs(accelerated / native - 1)
        assert np.nanmax(relative[:100], initial=0.0) <= 1e-12
        largest = max(largest, float(np.nanmax(relative[100:])))
    assert largest <= limit
    # A jump of 100,000 times still stays inside the usual limit for every route.
    assert jump > 1e5 or largest <= RELATIVE_TOLERANCE
    # Without a visible residue this test and the accepted difference are obsolete.
    assert jump < 1e8 or largest > RELATIVE_TOLERANCE


@pytest.mark.parametrize("case", ["high prices on a tiny grid", "spike"])
@pytest.mark.parametrize(("name", "order"), [("skew", 3), ("kurtosis", 4)])
def test_talib_moments_are_closer_to_exact_arithmetic(name: str, order: int, case: str) -> None:
    frame, length = CASES[case]().head(420), 7
    prices = frame["close"].to_numpy()
    native, accelerated = (values[length - 1 :] for values in _both_routes(name, frame, length))
    windows = np.lib.stride_tricks.sliding_window_view(prices, length)
    exact = np.array([_standardized_moment(window, order) for window in windows])
    assert np.abs(accelerated - exact).max() <= 1e-11
    assert np.abs(native - exact).max() > OSCILLATOR_FLOOR


@pytest.mark.parametrize(
    ("rows", "seed", "quiet", "length"),
    [(448, 30, [100.65] * 221 + [100.66], 224), (300, 64, [101.15] * 54 + [101.16], 56)],
)
def test_cti_keeps_a_residue_in_talib_when_a_quiet_market_moves(
    rows: int, seed: int, quiet: list[float], length: int
) -> None:
    prices = np.r_[candles(rows, step=0.05, tick=0.01, seed=seed)["close"].to_numpy(), quiet]
    exact = _trend_correlation(prices[-length:])
    native, accelerated = (abs(values[-1] - exact) for values in _both_routes("cti", _closes(prices), length))
    assert native <= 1e-13
    # Beyond the strict rule. The largest residue observed so far is 3e-8, which is no proven limit.
    assert _tolerance(exact, RATIO_FLOOR) < accelerated < 5e-8


def test_cti_is_closer_to_exact_arithmetic_in_talib_when_moves_vanish_beside_an_earlier_jump() -> None:
    length, errors = 56, []
    for seed in (1, 2, 3):
        prices = candles(400, step=1e-6, seed=seed)["close"].to_numpy().copy()
        prices[100] *= 1_000
        windows = np.lib.stride_tricks.sliding_window_view(prices, length)[101:]
        exact = np.array([_trend_correlation(window) for window in windows])
        routes = _both_routes("cti", _closes(prices), length)
        errors.append([np.abs(values[-len(exact) :] - exact).max() for values in routes])
    native, accelerated = np.max(errors, axis=0)
    assert accelerated <= 1e-13
    assert native > RELATIVE_TOLERANCE


@pytest.mark.parametrize("name", ["donchian", "ichimoku"])
def test_middle_lines_of_float32_prices_are_exact_in_talib_and_rounded_natively(name: str) -> None:
    build, frame = ROUTES[name].build, candles(seed=8).cast(pl.Float32)
    setting = {"include_chikou": False} if name == "ichimoku" else {}
    exact = _fields(frame.cast(pl.Float64).select(build(**setting, talib=False)))
    native, accelerated = (_fields(frame.select(build(**setting, talib=talib))) for talib in (False, True))
    assert_frame_equal(accelerated, exact, check_exact=True)
    assert set(native.dtypes) == {pl.Float32}
    # ISA takes the middle of two rounded lines and rounds again.
    assert_frame_equal(native.cast(pl.Float64), exact, rel_tol=float(np.finfo(np.float32).eps), abs_tol=0)
    assert not native.cast(pl.Float64).equals(exact)
    for band in {"DCL_20_20", "DCU_20_20"} & set(native.columns):
        assert native[band].cast(pl.Float64).equals(exact[band])


def test_skew_of_flat_prices_is_zero_in_talib_and_undefined_in_native() -> None:
    length = 14
    for case in ("always flat", "always zero", "flat then one tick"):
        frame = CASES[case]()
        span = frame.select(pl.col("close").rolling_max(length) - pl.col("close").rolling_min(length)).to_series()
        flat = (span == 0).fill_null(False).to_numpy()
        assert flat.any()
        native, accelerated = _both_routes("skew", frame, length)
        assert np.isnan(native[flat]).all()
        assert (accelerated[flat] == 0).all()
        for values in _both_routes("kurtosis", frame, length):
            assert np.isnan(values[flat]).all()


@pytest.mark.parametrize(("name", "setting"), ROUTE_SETTINGS)
def test_declared_route_is_the_one_that_runs(name: str, setting: dict[str, object], c_calls: list[str]) -> None:
    route, frame = ROUTES[name], candles(260)
    frame.select(route.build(**setting, talib=False))
    assert c_calls == []
    for wish in ({}, {"talib": True}):
        c_calls.clear()
        frame.select(route.build(**setting, **wish))
        assert set(c_calls) == route.functions


def test_ha_apply_passes_the_route_on(c_calls: list[str]) -> None:
    frame = candles(60)
    native = ha_apply(frame, talib=False)
    assert c_calls == []
    assert_frame_equal(ha_apply(frame), native, check_exact=True)
    assert set(c_calls) == {"HA"}


@pytest.mark.parametrize("name", ROUTES)
def test_absent_binding_uses_native(name: str, monkeypatch: pytest.MonkeyPatch, c_calls: list[str]) -> None:
    frame = CASES["missing middle"]()
    native = frame.select(ROUTES[name].build(talib=False))
    monkeypatch.setitem(Imports, "talib", False)
    for wish in ({}, {"talib": True}):
        assert_frame_equal(frame.select(ROUTES[name].build(**wish)), native, check_exact=True)
    assert c_calls == []


def test_an_absent_binding_never_turns_a_setting_into_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = candles(60)
    native = frame.select(ti.alma("close", sigma=0.005, talib=False))
    monkeypatch.setitem(Imports, "talib", False)
    assert_frame_equal(frame.select(ti.alma("close", sigma=0.005, talib=True)), native, check_exact=True)


@pytest.mark.parametrize("name", ROUTES)
@pytest.mark.parametrize("case", ["ordinary", "missing middle"])
def test_later_rows_leave_earlier_values_unchanged(name: str, case: str) -> None:
    # Chikou is the documented forward-looking Ichimoku line.
    setting: dict[str, object] = {"lookahead": False, "forward": True} if name == "ichimoku" else {}
    frame = CASES[case]()
    whole = frame.select(ROUTES[name].build(**setting))
    for rows in (60, 131, 135, 300):
        part = frame.head(rows).select(ROUTES[name].build(**setting))
        assert_frame_equal(part, whole.head(rows), check_exact=True)


def _assert_only_an_explicit_wish_fails(name: str, setting: dict[str, object], frame: pl.DataFrame) -> pl.DataFrame:
    """Check a setting without a C route: native by default, an error for talib=True."""
    build = ROUTES[name].build
    native = _fields(frame.select(build(**setting, talib=False)))
    for wish in ({}, {"talib": None}):
        assert_frame_equal(_fields(frame.select(build(**setting, **wish))), native, check_exact=True)
    with pytest.raises(ValueError, match="talib=True needs .*got"):
        build(**setting, talib=True)
    return native


@pytest.mark.parametrize(
    ("name", "setting"),
    [
        pytest.param("alma", {"dist_offset": 1.2}, id="alma offset above one"),
        pytest.param("alma", {"dist_offset": -0.1}, id="alma negative offset"),
        pytest.param("alma", {"sigma": 0.005}, id="alma sigma below the C minimum"),
        pytest.param("donchian", {"lower_length": 1, "upper_length": 5}, id="donchian one-bar band"),
        pytest.param("ichimoku", {"tenkan": 1, "kijun": 5, "senkou": 9}, id="ichimoku one-bar line"),
    ],
)
def test_settings_outside_the_c_range_stay_native(name: str, setting: dict[str, object], c_calls: list[str]) -> None:
    result = _assert_only_an_explicit_wish_fails(name, setting, candles(60))
    assert c_calls == []
    assert all(result[column].is_finite().any() for column in result.columns)


@pytest.mark.parametrize(
    ("name", "setting", "rows"),
    [
        ("skew", {"length": 1}, 60),
        ("skew", {"length": 2}, 60),
        ("kurtosis", {"length": 1}, 60),
        ("kurtosis", {"length": 3}, 60),
        ("kurtosis", {"length": 10_001}, 10_020),
        ("cti", {"length": 100_001}, 100_020),
        ("hma", {"length": 100_001}, 100_400),
        ("skew", {"length": 100_001}, 100_020),
        ("alma", {"length": 100_001}, 60),
        ("alma", {"length": 100_001}, 100_020),
        ("donchian", {"lower_length": 100_001}, 100_020),
        ("donchian", {"upper_length": 100_001}, 100_020),
        ("ichimoku", {"tenkan": 100_001}, 100_100),
        ("ichimoku", {"senkou": 100_001}, 100_100),
    ],
)
def test_lengths_outside_the_c_range_stay_native(
    name: str, setting: dict[str, object], rows: int, c_calls: list[str]
) -> None:
    result = _assert_only_an_explicit_wish_fails(name, setting, candles(rows))
    assert c_calls == []
    longest = max(setting.values())
    for column in result.columns:
        assert result[column].is_finite().any() == (3 < longest <= rows)


@pytest.mark.parametrize(
    ("name", "lengths", "limits"),
    [
        ("alma", ("length",), (1, 100_000)),
        ("cti", ("length",), (2, 100_000)),
        ("donchian", ("lower_length", "upper_length"), (2, 100_000)),
        ("hma", ("length",), (2, 100_000)),
        ("ichimoku", ("tenkan", "kijun", "senkou"), (2, 100_000)),
        ("kurtosis", ("length",), (4, 10_000)),
        ("skew", ("length",), (3, 100_000)),
    ],
)
def test_lengths_are_whole_numbers_on_every_route(name: str, lengths: tuple[str, ...], limits: tuple[int, int]) -> None:
    build, frame = ROUTES[name].build, candles(60)
    for parameter, talib in product(lengths, (None, False, True)):
        for length in (4.5, 5.0, True, 0, -3, None):
            with pytest.raises(ValueError, match=f"{parameter} must be an integer"):
                build(**{parameter: length}, talib=talib)
        expected = frame.select(build(**{parameter: 5}, talib=talib))
        assert_frame_equal(frame.select(build(**{parameter: np.int64(5)}, talib=talib)), expected, check_exact=True)
    # Both ends of the C range are still a TA-Lib setting.
    for parameter, length in product(lengths, limits):
        build(**{parameter: length}, talib=True)


@pytest.mark.parametrize("name", ["hma", "cti"])
def test_a_length_that_native_rejects_is_rejected_on_both_routes(name: str) -> None:
    for talib in (False, True):
        with pytest.raises((ValueError, pl.exceptions.ComputeError)):
            candles(60).select(ROUTES[name].build(length=1, talib=talib))


@pytest.mark.parametrize("name", ["hma", "cti", "skew", "kurtosis"])
@pytest.mark.parametrize("dtype", [pl.Float32, pl.Int32, pl.Int64, pl.UInt64, pl.Int128])
def test_span_routes_accept_every_price_type(name: str, dtype: pl.DataType) -> None:
    frame = CASES["missing middle"]().with_columns((pl.col("close") * 1_000).round(0).cast(dtype))
    for setting in ROUTES[name].settings[:4]:
        _assert_route_equals_native(name, setting, frame, str(dtype))


# Averages without an entry have no C function that gives their native values. hma
# has one, but indicators that smooth differences with it need the exact average.
MA_FUNCTIONS = {
    "dema": "DEMA",
    "ema": "EMA",
    "linreg": "LINEARREG",
    "midpoint": "MIDPOINT",
    "sma": "SMA",
    "t3": "T3",
    "tema": "TEMA",
    "trima": "TRIMA",
    "vidya": "VIDYA",
    "wma": "WMA",
}


@pytest.mark.parametrize("mode", ti.ma(None))
def test_ma_runs_only_the_declared_function(mode: str, c_calls: list[str]) -> None:
    frame = candles(60)
    frame.select(ti.ma(mode, "close", length=9, talib=False))
    assert c_calls == []
    frame.select(ti.ma(mode, "close", length=9, talib=True))
    assert set(c_calls) == ({MA_FUNCTIONS[mode]} if mode in MA_FUNCTIONS else set())


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(lambda talib: ti.ma("hma", "close", length=9, talib=talib), id="ma"),
        pytest.param(lambda talib: ti.zlma("close", 9, mamode="hma", talib=talib), id="zlma"),
        pytest.param(lambda talib: ti.efi("close", "volume", 9, mamode="hma", talib=talib), id="efi"),
        pytest.param(lambda talib: ti.bias("close", 9, mamode="hma"), id="bias"),
    ],
)
def test_inner_hma_stays_the_native_average(build: Callable[[bool], pl.Expr], c_calls: list[str]) -> None:
    frame = CASES["larger spike"]()
    accelerated = frame.select(build(True))
    assert "HMA" not in c_calls
    assert_frame_equal(accelerated, frame.select(build(False)), check_exact=True)


WINDOW_FUNCTIONS = {
    "MAX": (("high",), {}),
    "MIN": (("low",), {}),
    "MIDPRICE": (("high", "low"), {}),
    "ALMA": (("close",), {"sigma": 6.0, "offset": 0.85}),
}


def _defined_window_result(function: Callable[..., np.ndarray], sources: tuple[pl.Series, ...], length: int):
    """Spell out the rule: null for an incomplete or null window, then NaN, then the C value."""
    values = function(*(source.cast(pl.Float64).to_numpy().copy() for source in sources), timeperiod=length)
    prices = [source.to_list() for source in sources]
    expected: list[float | None] = []
    for row in range(len(sources[0])):
        window = [price for column in prices for price in column[max(row - length + 1, 0) : row + 1]]
        if row + 1 < length or None in window:
            expected.append(None)
        else:
            expected.append(math.nan if any(math.isnan(price) for price in window) else float(values[row]))
    return pl.Series(expected, dtype=pl.Float64)


@pytest.mark.parametrize("dtype", [pl.Float64, pl.Float32, pl.Int32, pl.Int64])
@pytest.mark.parametrize("name", WINDOW_FUNCTIONS)
def test_c_window_result_blanks_exactly_the_incomplete_windows(name: str, dtype: pl.DataType) -> None:
    import talib

    columns, parameters = WINDOW_FUNCTIONS[name]
    function = partial(getattr(talib, name), **parameters)
    for case, make in CASES.items():
        frame = make().head(300)
        if dtype.is_integer():
            frame = frame.with_columns((pl.col(columns) * 1_000).fill_nan(None).round(0))
        frame = frame.with_columns(pl.col(columns).cast(dtype, strict=False))
        sources = tuple(frame[column] for column in columns)
        for length in (2, 3, 56, 299, 300, 301):
            result = _price.c_window_result(function, sources, length)
            assert_series_equal(result, _defined_window_result(function, sources, length), check_exact=True)
            assert result.n_chunks() == 1, case


def test_complete_prices_skip_the_search_for_missing_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    class SearchedError(Exception):
        """The row-by-row search for missing values ran."""

    def searched(*args: object) -> pl.Series:
        raise SearchedError

    import talib

    monkeypatch.setattr(_price, "null_incomplete_windows", searched)
    for case, missing in (("ordinary", False), ("0 rows", False), ("5 rows", False), ("missing middle", True)):
        sources = (CASES[case]()["high"], CASES[case]()["low"])
        if missing:
            with pytest.raises(SearchedError):
                _price.c_window_result(talib.MIDPRICE, sources, 14)
        else:
            _price.c_window_result(talib.MIDPRICE, sources, 14)


@pytest.mark.parametrize("name", ROUTES)
@pytest.mark.parametrize("case", ["ordinary", "missing middle"])
def test_c_functions_never_hold_the_memory_of_the_user(name: str, case: str, monkeypatch: pytest.MonkeyPatch) -> None:
    import talib

    def overwriting(function: Callable[..., object]) -> Callable[..., object]:
        def run(*args: object, **kwargs: object) -> object:
            result = function(*args, **kwargs)
            for array in (value for value in args if isinstance(value, np.ndarray)):
                array[...] = -1.0
            return result

        return run

    frame, expected = CASES[case](), CASES[case]()
    result = frame.select(ROUTES[name].build())
    for function in ROUTES[name].functions:
        monkeypatch.setattr(talib, function, overwriting(getattr(talib, function)))
    assert_frame_equal(frame.select(ROUTES[name].build()), result, check_exact=True)
    assert_frame_equal(frame, expected, check_exact=True)


def _volume_cases(rows: int = 6_000) -> dict[str, pl.DataFrame]:
    """Return prices near 100 with different shares and lengths of pauses in trading."""
    random = np.random.default_rng(3)
    walk = np.round(100 * np.exp(np.cumsum(random.normal(0, 2e-4, rows))), 2)
    quiet = np.round(100 + np.cumsum(random.choice([-0.01, 0, 0.01], rows, p=[0.02, 0.96, 0.02])), 2)
    volume = np.round(random.lognormal(0, 1.5, rows), 4)

    def without(share: float) -> np.ndarray:
        return np.where(random.random(rows) < share, 0.0, volume)

    def paused(shortest: int, longest: int) -> np.ndarray:
        result = volume.copy()
        for start in range(100, rows - 100, 150):
            result[start : start + int(random.integers(shortest, longest + 1))] = 0
        return result

    cases = {
        "trades in every candle": (walk, volume),
        "20% without trades": (walk, without(0.2)),
        "60% without trades": (walk, without(0.6)),
        "quiet prices": (quiet, without(0.2)),
        "pauses shorter than fast": (walk, paused(8, 11)),
        "pauses longer than slow": (walk, paused(27, 60)),
    }
    return {
        name: pl.DataFrame({"close": close, "low": np.round(close - 0.02, 2), "volume": traded})
        for name, (close, traded) in cases.items()
    }


VOLUME_AVERAGES = {
    "vwma": lambda **kw: [ti.vwma("close", "volume", **kw)],
    "vwmacd": lambda **kw: ti.vwmacd("close", "volume", **kw),
    "avsl": lambda **kw: [ti.avsl("close", "low", "volume", **kw)],
}


@pytest.mark.parametrize("name", VOLUME_AVERAGES)
def test_volume_averages_agree_when_candles_have_no_trades(name: str) -> None:
    missing = 0
    for case, frame in _volume_cases().items():
        native, accelerated = (frame.select(VOLUME_AVERAGES[name](talib=talib)) for talib in (False, True))
        assert accelerated.schema == native.schema
        for column in native.columns:
            left, right = (values[column].fill_null(np.nan).to_numpy() for values in (native, accelerated))
            np.testing.assert_array_equal(np.isnan(right), np.isnan(left), err_msg=f"{case}: {column}")
            # Relative to the price: the lines are small differences of two averages near 100,
            # so their own size says nothing about the rounding error they carry.
            np.testing.assert_allclose(right, left, rtol=0, atol=RELATIVE_TOLERANCE * 100, err_msg=f"{case}: {column}")
        missing += int(native.to_series(-1).is_nan().sum())
    # Windows without any volume have no weighted average.
    assert missing > 1_000


@pytest.mark.parametrize(("name", "functions"), [("vwma", {"VWMA"}), ("vwmacd", {"VWMA"}), ("avsl", {"VWMA", "SMA"})])
def test_volume_averages_run_the_weighted_average_of_talib(name: str, functions: set[str], c_calls: list[str]) -> None:
    frame = candles(120)
    frame.select(VOLUME_AVERAGES[name](talib=False))
    assert c_calls == []
    frame.select(VOLUME_AVERAGES[name]())
    assert set(c_calls) == functions


def test_every_average_of_vwmacd_comes_from_talib(monkeypatch: pytest.MonkeyPatch) -> None:
    import talib

    periods = set()
    average = talib.VWMA

    def recorded(*arrays: np.ndarray, timeperiod: int) -> np.ndarray:
        periods.add(timeperiod)
        return average(*arrays, timeperiod=timeperiod)

    monkeypatch.setattr(talib, "VWMA", recorded)
    candles(120).select(ti.vwmacd("close", "volume"))
    assert periods == {12, 26, 9}


def test_control_a_one_candle_signal_needs_a_trade() -> None:
    """Control: the line has a value on the candle without trades, its own average has none."""
    frame = pl.DataFrame({"close": [10.0, 11.0, 12.0, 13.0, 14.0], "volume": [2.0, 2.0, 2.0, 0.0, 1.0]})
    line, histogram, signal = frame.select(ti.vwmacd("close", "volume", 2, 3, 1)).iter_columns()
    np.testing.assert_allclose(line.to_numpy(), [np.nan, np.nan, 0.5, 0.5, 4 / 3], rtol=1e-12)
    np.testing.assert_allclose(signal.to_numpy(), [np.nan, np.nan, 0.5, np.nan, 4 / 3], rtol=1e-12)
    np.testing.assert_allclose(histogram.to_numpy(), [np.nan, np.nan, 0, np.nan, 0], atol=1e-12)


def test_control_a_one_candle_volume_average_needs_a_trade() -> None:
    """Control: TA-Lib would print the price of a candle without trades."""
    frame = pl.DataFrame({"close": [10.0, 11.0, 12.0, 13.0], "volume": [2.0, 0.0, 3.0, 1.0]})
    average = frame.select(ti.vwma("close", "volume", 1)).to_series()
    np.testing.assert_array_equal(average.to_numpy(), [10, np.nan, 12, 13])
    line, histogram, signal = frame.select(ti.vwmacd("close", "volume", 1, 2, 1)).iter_columns()
    np.testing.assert_allclose(line.to_numpy(), [np.nan, np.nan, 0, 0.75], atol=1e-12)
    np.testing.assert_allclose(signal.to_numpy(), line.to_numpy(), atol=1e-12)
    np.testing.assert_allclose(histogram.to_numpy(), [np.nan, np.nan, 0, 0], atol=1e-12)


@pytest.mark.parametrize("length", [2, 5, 14, 56])
def test_vidya_and_ott_use_the_average_of_talib(length: int, c_calls: list[str]) -> None:
    import talib

    frame = candles(300)
    expected = talib.VIDYA(frame["close"].to_numpy(), timeperiod=length, cmoperiod=length)
    c_calls.clear()
    average = frame.select(ti.vidya("close", length)).to_series().to_numpy()
    center = _fields(frame.select(ti.ott("close", length))).to_series(1).to_numpy()
    assert c_calls == ["VIDYA", "VIDYA"]
    for actual in (average, center):
        np.testing.assert_array_equal(actual, expected)
        # The first value needs the change of every price in the window.
        assert np.flatnonzero(np.isfinite(actual))[0] == length


def test_control_vidya_settings_without_a_c_route(c_calls: list[str]) -> None:
    """Control: another drift stays native, and the length that TA-Lib refuses stays an error."""
    frame = candles(60)
    drifted = frame.select(ti.vidya("close", 14, drift=3))
    assert c_calls == []
    assert_frame_equal(drifted, frame.select(ti.vidya("close", 14, drift=3, talib=False)), check_exact=True)
    for build in (ti.vidya, partial(ti.ott, mamode="vidya")):
        with pytest.raises(Exception, match="Bad Parameter"):
            frame.select(build("close", length=1))


def test_control_smma_starts_from_the_native_vidya() -> None:
    """Control: TA-Lib has no value yet in the row that starts the recursion."""
    frame = candles(60)
    average = frame.select(ti.smma("close", 7, mamode="vidya"))
    assert average.to_series().is_finite().to_list() == [False] * 6 + [True] * 54
    assert_frame_equal(average, frame.select(ti.smma("close", 7, mamode="vidya", talib=False)), check_exact=True)
    for rows in (7, 8, 30):
        assert_frame_equal(frame.head(rows).select(ti.smma("close", 7, mamode="vidya")), average.head(rows))


def test_control_smma_starts_from_the_mean_with_native_dema() -> None:
    """Control: a native DEMA has no value yet in the row that starts the recursion.

    On exactly ``length`` prices both of its averages are the mean of these prices.
    """
    frame = candles(60)
    average = frame.select(ti.smma("close", 7, mamode="dema", talib=False))
    assert average.to_series().is_finite().to_list() == [False] * 6 + [True] * 54
    assert average.item(6, 0) == pytest.approx(frame["close"].head(7).mean(), rel=1e-15)
    for rows in (7, 8, 30):
        prefix = frame.head(rows).select(ti.smma("close", 7, mamode="dema", talib=False))
        assert_frame_equal(prefix, average.head(rows), check_exact=True)


@pytest.mark.parametrize("talib", [False, True])
@pytest.mark.parametrize("dtype", [pl.Float64, pl.Int64])
def test_connors_rsi_equals_talib_from_the_first_value(dtype: pl.DataType, talib: bool) -> None:
    import talib as c

    for seed in range(3):
        frame = candles(420, step=0.8, seed=seed).select((pl.col("close") * 100).round(0).cast(dtype))
        expected = c.CRSI(frame["close"].cast(pl.Float64).to_numpy())
        actual = frame.select(ti.crsi("close", talib=talib)).to_series().to_numpy()
        assert np.flatnonzero(np.isfinite(expected))[0] == 101
        np.testing.assert_allclose(actual, expected, rtol=0, atol=OSCILLATOR_FLOOR)


@pytest.mark.parametrize("dtype", [pl.Float64, pl.Int64])
@pytest.mark.parametrize("missing", [0, 5])
def test_the_first_price_has_no_streak_to_average(missing: int, dtype: pl.DataType) -> None:
    """While the price stands still, the start of the streak average never fades."""
    import talib

    cents = [10_000, 10_001, 10_000] + [10_001] * 99
    frame = pl.DataFrame({"close": pl.Series([None] * missing + cents, dtype=dtype)})
    expected = talib.CRSI(np.array(cents, dtype=np.float64))
    actual = frame.select(ti.crsi("close")).to_series().fill_null(math.nan).to_numpy()
    np.testing.assert_allclose(actual[missing:], expected, rtol=0, atol=OSCILLATOR_FLOOR)


@pytest.mark.parametrize("lengths", [(2, 3, 4), (5, 9, 3)])
def test_connors_rsi_equals_talib_for_short_rank_periods(lengths: tuple[int, int, int]) -> None:
    import talib

    frame = candles(200)
    actual = frame.select(ti.crsi("close", *lengths)).to_series()
    np.testing.assert_allclose(actual, talib.CRSI(frame["close"].to_numpy(), *lengths), rtol=0, atol=OSCILLATOR_FLOOR)


@pytest.mark.parametrize("case", ["ordinary", "spike", "high prices on a tiny grid"])
@pytest.mark.parametrize("length", [2, 10, 60])
def test_center_of_gravity_equals_talib(case: str, length: int) -> None:
    import talib

    frame = CASES[case]()
    prices = frame["close"].cast(pl.Float64).to_numpy().astype(np.float64)
    native = frame.select(ti.cg("close", length)).to_series().to_numpy()
    np.testing.assert_allclose(native, talib.CG(prices, length), rtol=4e-15, atol=0)


HLC = ("high", "low", "close")
CANDLES = (*HLC, "volume")


def _columns(frame: pl.DataFrame, names: tuple[str, ...]) -> tuple[np.ndarray, ...]:
    return tuple(frame[name].cast(pl.Float64).fill_null(math.nan).to_numpy().astype(np.float64) for name in names)


def _klinger(frame: pl.DataFrame, periods: tuple[int, int, int]) -> np.ndarray:
    """Call TA-Lib's KVO on each stretch of complete candles."""
    import talib

    arrays = np.stack(_columns(frame, CANDLES))
    expected = np.full((len(frame), 2), np.nan)
    complete = np.concatenate(([False], np.isfinite(arrays).all(axis=0), [False]))
    for start, stop in np.flatnonzero(complete[1:] != complete[:-1]).reshape(-1, 2):
        expected[start:stop] = np.column_stack(talib.KVO(*arrays[:, start:stop], *periods))
    return expected


@pytest.mark.parametrize("periods", [(34, 55, 13), (5, 9, 20)])
@pytest.mark.parametrize("case", ["ordinary", "always flat", "bars without volume", "missing start"])
def test_klinger_oscillator_is_the_one_of_talib(case: str, periods: tuple[int, int, int]) -> None:
    frame = CASES[case]()
    expected = _klinger(frame, periods)
    assert np.isfinite(expected[80:]).all()
    for choice in ({}, {"mamode": None}):
        np.testing.assert_array_equal(frame.select(ti.kvo(*CANDLES, *periods, **choice)).to_numpy(), expected)


@pytest.mark.parametrize("missing", [None, math.nan])
@pytest.mark.parametrize("column", CANDLES)
def test_klinger_oscillator_starts_again_after_an_incomplete_candle(column: str, missing: float | None) -> None:
    # The candles between the second and the third gap are too few for a value.
    gaps = [70, 200, 215]
    frame = candles(seed=9).with_row_index("row")
    frame = frame.with_columns(
        pl.when(pl.col("row").is_in(gaps)).then(pl.lit(missing)).otherwise(pl.col(column)).alias(column)
    )
    expression = ti.kvo(*CANDLES)
    actual = frame.select(expression).to_numpy()
    np.testing.assert_array_equal(actual, _klinger(frame, (34, 55, 13)))
    assert np.isnan(actual[gaps]).all()
    assert np.isnan(actual[201:215]).all()
    np.testing.assert_array_equal(actual[216:], frame[216:].select(expression).to_numpy())
    assert np.isfinite(actual[-1]).all()


@pytest.mark.parametrize("periods", [(1, 55, 13), (34, 1, 13), (34, 55, 1)])
def test_control_klinger_periods_without_a_c_route_keep_our_formula(periods: tuple[int, int, int]) -> None:
    frame = candles(300)
    default, explicit = (frame.select(ti.kvo(*CANDLES, *periods, **choice)) for choice in ({}, {"mamode": "ema"}))
    assert_frame_equal(default, explicit)
    assert np.isfinite(default.to_numpy()[-1]).all()


def _relative_volatility(prices: np.ndarray, length: int) -> np.ndarray:
    import talib

    return talib.RVI(prices, timeperiod=length, stddevperiod=10)


@pytest.mark.parametrize("length", [1, 14, 30])
@pytest.mark.parametrize("case", ["ordinary", "always flat", "missing start"])
def test_relative_volatility_is_the_one_of_talib(case: str, length: int) -> None:
    frame = CASES[case]()
    high, low, close = (_relative_volatility(prices, length) for prices in _columns(frame, HLC))
    assert np.isfinite(close[60:]).all()
    expected = {"": close, "refined": 0.5 * (high + low), "thirds": (high + low + close) / 3}
    for mode, values in expected.items():
        for choice in ({}, {"mamode": None}):
            setting = {mode: True, **choice} if mode else choice
            actual = frame.select(ti.rvi("close", "high", "low", length=length, scalar=1.0, **setting)).to_series()
            np.testing.assert_allclose(actual, values / 100, rtol=1e-15)
            actual = frame.select(ti.rvi("close", "high", "low", length=length, **setting)).to_series()
            np.testing.assert_array_equal(actual, values)


@pytest.mark.parametrize("missing", [None, math.nan])
def test_relative_volatility_starts_again_after_a_missing_price(missing: float | None) -> None:
    """TA-Lib alone would repeat its last value on the missing candle and the next one."""
    # The candles between the second and the third gap are too few for a value.
    gaps = [70, 200, 215]
    frame = candles(300).with_row_index("row")
    frame = frame.with_columns(
        pl.when(pl.col("row").is_in(gaps)).then(pl.lit(missing)).otherwise("close").alias("close")
    )
    prices = _columns(frame, ("close",))[0]
    expected = np.full(len(frame), np.nan)
    for start, stop in ((0, 70), (71, 200), (201, 215), (216, 300)):
        expected[start:stop] = _relative_volatility(prices[start:stop], 14)
    assert np.isfinite(expected[-1])
    np.testing.assert_array_equal(frame.select(ti.rvi("close")).to_series().to_numpy(), expected)
    # The line fit of TA-Lib adds up its window anew every 32 times length rows.
    fitted = frame.select(ti.inertia("close", length=2)).to_series().to_numpy()
    assert np.isfinite(fitted[[69, -1]]).all()
    assert np.isnan(fitted[gaps]).all()
    later = frame[216:].select(ti.inertia("close", length=2)).to_series().to_numpy()
    returned = np.isfinite(fitted[216:])
    np.testing.assert_allclose(fitted[216:][returned], later[returned], rtol=1e-12)


@pytest.mark.parametrize("mode", ["", "refined", "thirds"])
def test_inertia_fits_its_line_to_the_volatility_index_of_talib(mode: str) -> None:
    frame = candles(300)
    setting = {mode: True} if mode else {}
    index = frame.select(ti.rvi("close", "high", "low", length=9, **setting).alias("index"))
    expected = index.select(ti.linreg("index", length=20)).to_series()
    first = 9 + 9 - 1 + 19
    assert np.isnan(expected[first - 1])
    assert np.isfinite(expected[first])
    for choice in ({}, {"mamode": None}):
        actual = frame.select(ti.inertia("close", "high", "low", rvi_length=9, **setting, **choice)).to_series()
        assert_series_equal(actual, expected, check_names=False, check_exact=True)


def test_control_volatility_settings_without_a_c_route_keep_our_formula() -> None:
    frame = candles(300)
    default, explicit = (frame.select(ti.rvi("close", drift=2, **choice)) for choice in ({}, {"mamode": "ema"}))
    assert_frame_equal(default, explicit)
    assert np.isfinite(default.to_numpy()[-1]).all()
    for length in (0, -3):
        assert np.isnan(frame.select(ti.rvi("close", length=length)).to_numpy()).all()
    assert np.isnan(frame.select(ti.rvi("close", length=1, mamode="ema")).to_numpy()).all()


@pytest.mark.parametrize(
    "indicator",
    [
        partial(ti.kvo, *CANDLES),
        partial(ti.rvi, "close"),
        partial(ti.rvi, "close", "high", "low", refined=True),
        partial(ti.inertia, "close"),
    ],
    ids=["kvo", "rvi", "rvi refined", "inertia"],
)
def test_the_default_formula_follows_the_route(
    indicator: Callable[..., object], monkeypatch: pytest.MonkeyPatch
) -> None:
    frame = candles(300)
    accelerated = frame.select(indicator())
    native = frame.select(indicator(talib=False))
    assert_frame_equal(native, frame.select(indicator(mamode="ema", talib=False)))
    # The formulas differ, not only their rounding.
    assert np.abs(accelerated.to_numpy()[-100:] - native.to_numpy()[-100:]).max() > 0.1
    monkeypatch.setitem(Imports, "talib", False)
    assert_frame_equal(frame.select(indicator()), native)


@dataclass(frozen=True)
class NativeOnly:
    """One row on which the first output of a direct TA-Lib call is not the native value."""

    native: pl.Expr
    function: str
    inputs: tuple[str, ...]
    parameters: tuple[float, ...]
    case: str
    row: int
    floor: float = 1e-10


HLV = ("high", "low", "volume")
# The absolute floors follow the unit: price levels 1e-15, differences and ratios
# 1e-12, percentages and oscillators 1e-10, scaled volume results 1e-9 or 1e-18.
NATIVE_ONLY = {
    "cmf zero volume": NativeOnly(
        ti.cmf(*HLC, "volume"), "CMF", (*HLC, "volume"), (20,), "bars without volume", 239, 1e-12
    ),
    "cvi flat": NativeOnly(ti.cvi("high", "low"), "CVI", ("high", "low"), (10, 10), "always flat", 19),
    "er flat": NativeOnly(ti.er("close"), "ER", ("close",), (10,), "flat then one tick", 129, 1e-12),
    "er drift": NativeOnly(ti.er("close"), "ER", ("close",), (10,), "spike", 1875, 1e-12),
    "fisher": NativeOnly(ti.fisher("high", "low")[0], "FISHER", ("high", "low"), (9,), "ordinary", 10),
    "imi flat": NativeOnly(ti.imi("open", "close"), "IMI", ("open", "close"), (14,), "always flat", 13),
    "kdj": NativeOnly(ti.kdj(*HLC)[0], "KDJ", HLC, (9, 3, 13, 3, 13), "ordinary", 20),
    "mama after a pause": NativeOnly(
        ti.mama("close"), "MAMA", ("close",), (0.5, 0.05), "flat then one tick", 131, 1e-15
    ),
    "marketfi zero volume": NativeOnly(ti.marketfi(*HLV), "MARKETFI", HLV, (), "bars without volume", 0, 1e-18),
    "massi flat": NativeOnly(ti.massi("high", "low"), "MASSI", ("high", "low"), (9, 25), "always flat", 40),
    "mcgd warm-up": NativeOnly(ti.mcgd("close"), "MCGD", ("close",), (10,), "ordinary", 0, 1e-15),
    "median beside NaN": NativeOnly(ti.median("close"), "MEDIAN", ("close",), (30,), "NaN middle", 282, 1e-15),
    "nvi length": NativeOnly(ti.nvi("close", "volume", 7), "NVI", ("close", "volume"), (), "ordinary", 60),
    "nvi missing start": NativeOnly(ti.nvi("close", "volume"), "NVI", ("close", "volume"), (), "missing start", 0),
    "pvt first row": NativeOnly(ti.pvt("close", "volume"), "PVT", ("close", "volume"), (), "ordinary", 0, 1e-9),
    "qstick drift": NativeOnly(ti.qstick("open", "close"), "QSTICK", ("open", "close"), (10,), "spike", 113, 1e-12),
    "rma seed": NativeOnly(ti.rma("close"), "RMA", ("close",), (10,), "ordinary", 0, 1e-15),
    "rma after a gap": NativeOnly(ti.rma("close", presma=True), "RMA", ("close",), (10,), "missing middle", 130, 1e-15),
    "ui zero peak": NativeOnly(ti.ui("close", 4), "ULCER_ROLL", ("close",), (4,), "always zero", 6),
    "vhf flat": NativeOnly(ti.vhf("close"), "VHF", ("close",), (28,), "always flat", 28, 1e-12),
    "wad first row": NativeOnly(ti.wad(*HLC), "WAD", HLC, (), "ordinary", 0, 1e-12),
    "cg zero prices": NativeOnly(ti.cg("close"), "CG", ("close",), (10,), "always zero", 9, 1e-12),
    "cksp sma": NativeOnly(ti.cksp(*HLC), "CKSP", HLC, (10, 3.0, 20), "ordinary", 60, 1e-12),
    "cksp rma after a gap": NativeOnly(
        ti.cksp(*HLC, tvmode=True), "CKSP", HLC, (10, 1.0, 9), "missing middle", 130, 1e-12
    ),
    "dpo centered": NativeOnly(ti.dpo("close"), "DPO", ("close",), (20,), "ordinary", 60, 1e-12),
    "dpo drift": NativeOnly(ti.dpo("close", centered=False), "DPO", ("close",), (20,), "spike", 1500, 1e-12),
    "emv zero volume": NativeOnly(ti.emv(*HLV), "EMV", HLV, (1, 10000.0), "bars without volume", 110, 1e-9),
    "ssf start": NativeOnly(ti.ssf("close"), "SSF", ("close",), (20,), "ordinary", 25, 1e-15),
}


# cksp and ui use TA-Lib in one mode, and mama is meant to use it again. So they accept the argument.
WITHOUT_ROUTE = sorted({label.split()[0] for label in NATIVE_ONLY} - {"cksp", "mama", "ui"})


@pytest.mark.parametrize("name", WITHOUT_ROUTE)
def test_an_indicator_without_a_route_rejects_the_argument(name: str) -> None:
    parameters = inspect.signature(getattr(ti, name)).parameters.values()
    required = [parameter.name for parameter in parameters if parameter.default is parameter.empty]
    with pytest.raises(TypeError, match="unexpected keyword argument 'talib'"):
        getattr(ti, name)(*required, talib=True)


@pytest.mark.parametrize("example", NATIVE_ONLY.values(), ids=NATIVE_ONLY)
def test_native_only_indicator_still_differs(example: NativeOnly) -> None:
    import talib

    frame = CASES[example.case]()
    native = _fields(frame.select(example.native)).to_series()
    prices = (frame[name].cast(pl.Float64).to_numpy().astype(np.float64) for name in example.inputs)
    outputs = getattr(talib, example.function)(*prices, *example.parameters)
    accelerated = outputs[0] if isinstance(outputs, tuple) else outputs
    assert example.row in _mismatch(native.cast(pl.Float64).to_numpy(), accelerated, example.floor)
