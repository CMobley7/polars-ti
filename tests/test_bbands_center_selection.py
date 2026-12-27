"""Public coverage for selectable BBANDS centers and legacy SMA composition."""

import math
from fractions import Fraction
from random import Random
from statistics import pstdev, stdev

import numpy as np
import polars as pl
import pytest
from numpy.typing import NDArray

import polars_ti as ti
from polars_ti.ma import _PL_MA_FUNCS, ma
from polars_ti.maps import Imports

_PRICES = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
_LEAVES = ("BBL", "BBM", "BBU", "BBB", "BBP")
_NEEDS_C = pytest.mark.skipif(not Imports["talib"], reason="requires actual TA-Lib")


def _select(frame: pl.DataFrame, expr: pl.Expr, props: str) -> pl.Series:
    name = f"BBANDS{props}"
    leaf_names = [f"{leaf}{props}" for leaf in _LEAVES]
    query = frame.lazy().select(expr)
    schema = pl.Schema({name: pl.Struct([pl.Field(leaf, pl.Float64) for leaf in leaf_names])})
    assert query.collect_schema() == schema
    result = query.collect()
    assert result.schema == schema
    assert frame.select(expr).equals(result)
    outer = result[name]
    assert outer.struct.fields == leaf_names
    assert outer.is_null().to_list() == [False] * len(frame)
    return outer


def _mask(values: pl.Series) -> str:
    return "".join("N" if value is None else "x" if math.isnan(value) else "V" for value in values)


def _values(value: pl.Series) -> list[pl.Series]:
    return [value.struct.field(name) for name in value.struct.fields]


@pytest.mark.parametrize("mode", ["ema", "wma"])
@pytest.mark.parametrize("ddof", [0, 1])
def test_native_bands_use_raw_close_deviation_and_selected_center(mode: str, ddof: int) -> None:
    frame = pl.DataFrame({"close": _PRICES})
    suffix = "_ddof1" if ddof else ""
    expr = ti.bbands("close", 3, 2.0, ddof, False, 0, mamode=mode.upper())
    fields = _select(frame, expr, f"_3_2.0_ma{mode}{suffix}").struct.unnest()
    previous = Fraction(7, 3)
    for row in range(2, len(_PRICES)):
        window = _PRICES[row - 2 : row + 1]
        if mode == "ema":
            center = previous if row == 2 else (previous + Fraction(window[-1])) / 2
            previous = center
        else:
            center = sum((weight * Fraction(price) for weight, price in enumerate(window, start=1)), Fraction(0)) / 6
        deviation = stdev(window) if ddof else pstdev(window)
        lower = float(center) - 2 * deviation
        upper = float(center) + 2 * deviation
        expected = (
            lower,
            float(center),
            upper,
            100 * (upper - lower) / float(center),
            (window[-1] - lower) / (upper - lower),
        )
        assert fields.row(row) == pytest.approx(expected)
    assert fields.to_series(1)[2:4].to_list() == pytest.approx([7 / 3, 31 / 6] if mode == "ema" else [17 / 6, 17 / 3])


@pytest.mark.parametrize("mode", sorted(_PL_MA_FUNCS.keys() - {"sma"}))
def test_native_registry_centers_match_the_existing_dispatcher(mode: str) -> None:
    frame = pl.DataFrame({"close": [float(row + 1 + row % 3) for row in range(64)]})
    expr = ti.bbands("close", mamode=mode, talib=False)
    bands = _select(frame, expr, f"_5_2.0_ma{mode}")
    expected = frame.select(ma(mode, pl.col("close").cast(pl.Float64), length=5, talib=False)).to_series()
    assert bands.struct[1].equals(expected, check_names=False)


@pytest.mark.parametrize("gap", [None, math.nan])
@pytest.mark.parametrize("offset", [-10, -1, 0, 1, 10])
@pytest.mark.parametrize("accelerated", [False, True])
def test_variant_gap_masks_and_offsets(gap: float | None, offset: int, accelerated: bool) -> None:
    if accelerated and not Imports["talib"]:
        pytest.skip("requires actual TA-Lib")
    frame = pl.DataFrame({"close": [1.0, 2.0, 4.0, gap, 8.0, 16.0, 32.0, 64.0]})
    ddof = 0 if accelerated else 1
    props = "_3_2.0_maema" if accelerated else "_3_2.0_maema_ddof1"
    expr = ti.bbands("close", 3, 2.0, ddof, accelerated, offset, mamode="ema")
    result = _select(frame, expr, props)
    if accelerated:
        expected = ["xxVxxxxx"] * 5
    else:
        width_mask = "NNVNNNVV" if gap is None else "NNVxxxVV"
        expected = [width_mask, "xxVVVVVV", width_mask, width_mask, width_mask]
    pad = "x" if accelerated else "N"
    for leaf, mask in zip(_values(result), expected, strict=True):
        shifted = "".join(mask[row - offset] if 0 <= row - offset < len(frame) else pad for row in range(len(frame)))
        assert _mask(leaf) == shifted
    unshifted = frame.select(ti.bbands("close", 3, 2.0, ddof, accelerated, 0, mamode="ema")).to_series()
    for leaf, original in zip(_values(result), _values(unshifted), strict=True):
        shifted = original.shift(offset, fill_value=math.nan) if accelerated else original.shift(offset)
        assert leaf.equals(shifted)


@pytest.mark.parametrize("dtype", [pl.Float32, pl.Int8])
@pytest.mark.parametrize("count", [0, 2, 8])
def test_native_variant_schema_and_independent_center_warmup(dtype: pl.DataType, count: int) -> None:
    source = pl.Series("close", [1, 2, 4, 8, 16, 32, 64, 100][:count], dtype=dtype)
    frame = pl.concat([source[:1].to_frame(), source[1:].to_frame()], rechunk=False)
    if count:
        assert frame.n_chunks() == 2
    expr = ti.bbands("close", 3, 2.0, 0, False, 0, mamode="ema")
    result = _select(frame, expr, "_3_2.0_maema")
    reference = frame.cast(pl.Float64).select(expr).to_series()
    assert result.equals(reference)
    if count == 2:
        # Two prices are too few for the mean that starts an average of length 3.
        assert [_mask(leaf) for leaf in _values(result)] == ["NN", "xx", "NN", "NN", "NN"]


@pytest.mark.parametrize("ddof", [3, 255])
def test_native_ddof_can_make_only_the_width_undefined(ddof: int) -> None:
    frame = pl.DataFrame({"close": _PRICES})
    expr = ti.bbands("close", 3, 2.0, ddof, True, mamode="ema")
    fields = _values(_select(frame, expr, f"_3_2.0_maema_ddof{ddof}"))
    assert fields[1][2:4].to_list() == pytest.approx([7 / 3, 31 / 6])
    for field in (fields[0], *fields[2:]):
        assert _mask(field) == "NNNNNN"


@pytest.mark.parametrize("price", [0.0, 4.0])
@pytest.mark.parametrize("accelerated", [False, True])
def test_zero_width_and_zero_center_preserve_backend_division_policy(price: float, accelerated: bool) -> None:
    if accelerated and not Imports["talib"]:
        pytest.skip("requires actual TA-Lib")
    frame = pl.DataFrame({"close": [price] * 5})
    bands = _select(frame, ti.bbands("close", length=3, mamode="ema", talib=accelerated), "_3_2.0_maema")
    lower, middle, upper, bandwidth, percent = _values(bands)
    assert lower[2:].to_list() == middle[2:].to_list() == upper[2:].to_list() == [price] * 3
    assert _mask(bandwidth[2:]) == ("VVV" if price else "xxx" if accelerated else "NNN")
    if price:
        assert bandwidth[2:].to_list() == [0.0] * 3
    assert _mask(percent[2:]) == ("xxx" if accelerated else "NNN")


@pytest.mark.parametrize("mode", ["unknown", "ema ", ""])
def test_reject_unsupported_modes_before_historical_ma_fallback(mode: str) -> None:
    with pytest.raises(ValueError, match="mamode"):
        ti.bbands("close", mamode=mode)


@pytest.mark.parametrize("mode", [None, 1, True])
def test_reject_nonstring_ma_selector(mode: None | int) -> None:
    with pytest.raises(TypeError, match="mamode"):
        ti.bbands("close", mamode=mode)


@pytest.mark.parametrize("mode", ["kama", "MAMA"])
@pytest.mark.parametrize("ddof,requested", [(0, False), (1, True), (0, True)])
def test_reject_C_only_mode_without_an_eligible_backend(mode: str, ddof: int, requested: bool) -> None:
    if ddof == 0 and requested and Imports["talib"]:
        pytest.skip("direct C BBANDS can use this mode")
    with pytest.raises(ValueError, match=mode.lower()):
        ti.bbands("close", ddof=ddof, talib=requested, mamode=mode)


@pytest.mark.parametrize("length", [-1, 0, False, 2.5])
def test_new_native_centers_validate_length_before_dispatch(length: int | float) -> None:
    with pytest.raises(ValueError, match="length"):
        ti.bbands("close", length=length, talib=False, mamode="ema")


def test_hma_requires_positive_half_window() -> None:
    with pytest.raises(ValueError, match="length"):
        ti.bbands("close", length=1, talib=True, mamode="hma")


@pytest.mark.parametrize("ddof", [-1, 256, False, True, 1.5, 1.0])
def test_new_native_centers_validate_ddof(ddof: int | float) -> None:
    with pytest.raises(ValueError, match="ddof"):
        ti.bbands("close", ddof=ddof, talib=False, mamode="ema")


@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.parametrize(
    "mode,option,duration",
    [
        ("EmA", "ddof", np.timedelta64(0, "ns")),
        ("EmA", "ddof", np.timedelta64(1, "ns")),
        ("EmA", "length", np.timedelta64(3, "ns")),
        ("EmA", "ddof", np.timedelta64(1, "D")),
        ("EmA", "length", np.timedelta64("NaT", "ns")),
        ("rma", "length", np.timedelta64(3, "ns")),
        ("kama", "ddof", np.timedelta64(1, "ns")),
    ],
)
def test_non_sma_rejects_durations_at_construction(
    mode: str, option: str, duration: np.timedelta64, requested: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    if Imports["talib"]:
        import talib

        def fail_if_called(*args: NDArray[np.float64] | int | float) -> None:
            pytest.fail("A duration option reached TA-Lib BBANDS")

        monkeypatch.setattr(talib, "BBANDS", fail_if_called)

    options = {"length": 3, "ddof": 0, option: duration}
    with pytest.raises(ValueError, match=rf"\b{option}\b"):
        ti.bbands("close", mamode=mode, talib=requested, **options)


@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.parametrize("length", [np.int32(3), np.uint64(3)])
@pytest.mark.parametrize("ddof,props", [(np.int64(0), "_3_2.0_maema"), (np.uint8(1), "_3_2.0_maema_ddof1")])
def test_non_sma_accepts_genuine_numpy_integer_options(
    length: np.signedinteger | np.unsignedinteger,
    ddof: np.signedinteger | np.unsignedinteger,
    props: str,
    requested: bool,
) -> None:
    frame = pl.DataFrame({"close": _PRICES})
    actual = _select(frame, ti.bbands("close", length=length, ddof=ddof, mamode="EMA", talib=requested), props)
    expected = _select(frame, ti.bbands("close", length=3, ddof=int(ddof), mamode="ema", talib=requested), props)
    assert actual.equals(expected)


@pytest.mark.parametrize("reverse", [False, True])
def test_variant_names_coexist_in_nested_append_flattened_and_study_calls(reverse: bool) -> None:
    frame = pl.DataFrame({"close": _PRICES})
    cases = [
        ("ema", 0, "BBANDS_3_2.0_maema"),
        ("EmA", 1, "BBANDS_3_2.0_maema_ddof1"),
        ("wma", 0, "BBANDS_3_2.0_mawma"),
    ]
    if reverse:
        cases.reverse()
    names = [name for _, _, name in cases]
    expressions = [ti.bbands("close", 3, 2.0, ddof, False, mamode=mode) for mode, ddof, _ in cases]
    direct = frame.select(*expressions)
    assert direct.columns == names
    assert frame.lazy().select(*expressions).collect().equals(direct)
    appended = frame
    for mode, ddof, name in cases:
        appended = appended.ti.bbands(length=3, mamode=mode, ddof=ddof, talib=False, append=True)
        flat = frame.ti.bbands(length=3, mamode=mode, ddof=ddof, talib=False, col_numbers=(0, 1, 2, 3, 4))
        assert flat.equals(direct.select(name).unnest(name))
    assert appended.columns == ["close", *names]
    assert appended.select(*names).equals(direct)
    study = ti.Study(
        name="different bands",
        ti=[dict(kind="bbands", length=3, mamode=mode, ddof=ddof, talib=False) for mode, ddof, _ in cases],
    )
    assert frame.ti.study(study, errors="raise").select(*names).equals(direct)
    assert frame.select(expressions[0].alias("my_bands"))["my_bands"].equals(direct[names[0]], check_names=False)


@_NEEDS_C
@pytest.mark.parametrize("mode", ["sma", "ema", "wma", "dema", "tema", "trima", "kama", "mama", "t3"])
def test_accelerated_ma_modes_select_the_direct_C_enum_and_joint_lookback(
    mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import talib

    prices = [float(row + 1 + row % 3) for row in range(361)]
    frame = pl.DataFrame({"close": prices})
    actual_call = talib.BBANDS
    calls: list[tuple[int, float, float, int]] = []

    def spy(
        values: NDArray[np.float64], timeperiod: int, nbdevup: float, nbdevdn: float, matype: int
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        calls.append((timeperiod, nbdevup, nbdevdn, matype))
        return actual_call(values, timeperiod, nbdevup, nbdevdn, matype)

    monkeypatch.setattr(talib, "BBANDS", spy)
    enum = getattr(talib.MA_Type, mode.upper())
    length = 50
    expr = ti.bbands("close", length=length, mamode=mode.upper(), talib=True)
    props = f"_{length}_2.0" if mode == "sma" else f"_{length}_2.0_ma{mode}"
    result = _select(frame, expr, props)
    assert calls == [(length, 2.0, 2.0, enum)] * 2
    upper, middle, lower = actual_call(np.array(prices), length, 2.0, 2.0, enum)
    spread = upper - lower
    expected = (lower, middle, upper, 100 * spread / middle, (prices - lower) / spread)
    for leaf, values in zip(_values(result), expected, strict=True):
        assert leaf.null_count() == 0
        np.testing.assert_allclose(leaf.to_numpy(), values)
    finite = np.flatnonzero(np.isfinite(middle))
    if mode == "mama":
        standalone, _ = talib.MAMA(np.array(prices))
        assert np.flatnonzero(np.isfinite(standalone))[0] == 32
        assert finite[0] == 49
    for row in finite:
        width = 2.0 * pstdev(prices[row - length + 1 : row + 1])
        assert upper[row] - middle[row] == pytest.approx(width, rel=1e-10)
        assert middle[row] - lower[row] == pytest.approx(width, rel=1e-10)


@_NEEDS_C
def test_native_only_and_sample_width_bypass_C(monkeypatch: pytest.MonkeyPatch) -> None:
    import talib

    def reject(*args: int, **kwargs: int) -> None:
        pytest.fail("BBANDS entered TA-Lib for a native-only option")

    monkeypatch.setattr(talib, "BBANDS", reject)
    frame = pl.DataFrame({"close": _PRICES})
    rma = _select(frame, ti.bbands("close", length=3, mamode="rma"), "_3_2.0_marma")
    # The dispatcher starts RMA at the first price and uses alpha=1/3.
    assert rma.struct[1][:4].to_list() == pytest.approx([1, 4 / 3, 20 / 9, 112 / 27])
    ema = _select(frame, ti.bbands("close", length=3, ddof=1, mamode="ema"), "_3_2.0_maema_ddof1")
    assert ema.struct[1][2:4].to_list() == pytest.approx([7 / 3, 31 / 6])


@_NEEDS_C
@pytest.mark.parametrize("size", [0, 2])
def test_C_variants_declare_typed_empty_and_short_bands(size: int) -> None:
    frame = pl.DataFrame({"close": pl.Series([1] * size, dtype=pl.Int8)})
    bands = _select(frame, ti.bbands("close", length=3, mamode="ema"), "_3_2.0_maema")
    assert [_mask(leaf) for leaf in _values(bands)] == ["x" * size] * 5


@_NEEDS_C
@pytest.mark.parametrize("length", [1, 100_001])
def test_C_variant_preserves_direct_C_period_exceptions(length: int) -> None:
    import talib

    frame = pl.DataFrame({"close": _PRICES})
    with pytest.raises(Exception, match="TA_BAD_PARAM") as error:
        talib.BBANDS(np.array(_PRICES), length, 2.0, 2.0, talib.MA_Type.EMA)
    expr = ti.bbands("close", length=length, mamode="ema")
    with pytest.raises(type(error.value), match="TA_BAD_PARAM"):
        frame.select(expr)


@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.parametrize("ddof", [0, 1, 3])
def test_explicit_SMA_retains_legacy_positional_arguments_and_field_names(requested: bool, ddof: int) -> None:
    frame = pl.DataFrame({"close": _PRICES})
    current = ti.bbands("close", 3, 2, ddof, requested, -1, mamode="SmA")
    result = _select(frame, current, "_3_2")
    legacy = frame.select(ti.bbands("close", 3, 2, ddof, requested, -1)).to_series()
    assert result.equals(legacy)


@pytest.mark.parametrize("mode", [None, "SmA"])
@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.parametrize(
    "option,duration,props",
    [
        ("ddof", np.timedelta64(0, "ns"), "_3_2.0"),
        ("length", np.timedelta64(3, "ns"), "_3 nanoseconds_2.0"),
        ("ddof", np.timedelta64(1, "ns"), None),
    ],
)
def test_sma_keeps_legacy_duration_option_behavior(
    mode: str | None, requested: bool, option: str, duration: np.timedelta64, props: str | None
) -> None:
    options = {"length": 3, "ddof": 0, option: duration}
    mode_option = {} if mode is None else {"mamode": mode}
    if not (requested and Imports["talib"] and props is not None):
        with pytest.raises(TypeError, match="numpy.timedelta64"):
            ti.bbands("close", talib=requested, **options, **mode_option)
        return

    frame = pl.DataFrame({"close": _PRICES})
    result = _select(frame, ti.bbands("close", talib=requested, **options, **mode_option), props)
    assert [_mask(leaf) for leaf in _values(result)] == ["xxVVVV"] * 5
    fields = result.struct.unnest()
    for row in range(2, len(_PRICES)):
        window = _PRICES[row - 2 : row + 1]
        middle = sum(window) / len(window)
        deviation = 2 * pstdev(window)
        lower = middle - deviation
        upper = middle + deviation
        spread = upper - lower
        assert fields.row(row) == pytest.approx(
            (lower, middle, upper, 100 * spread / middle, (window[-1] - lower) / spread)
        )


def test_legacy_SMA_keeps_its_inner_backend_and_flattened_aliases() -> None:
    frame = pl.DataFrame({"close": [1.0, 2.0, 4.0, None, 8.0, 16.0, 32.0, 64.0]})
    native_width = frame.select(ti.bbands("close", length=3, ddof=1, talib=False)).to_series()
    center = native_width.struct[1]
    assert _mask(center) == "NNVNNNVV"
    legacy_native = frame.ti.bbands(
        length=3, ddof=1, talib=False, col_names=("lower", "center", "upper", "width", "percent")
    )
    assert legacy_native.columns == ["lower", "center", "upper", "width", "percent"]
    assert legacy_native["center"].equals(center, check_names=False)
    legacy_default = frame.ti.bbands(length=3, ddof=1, col_names=("lower", "center", "upper", "width", "percent"))
    assert _mask(legacy_default["center"]) == ("xxVxxxxx" if Imports["talib"] else "NNVNNNVV")


@pytest.mark.parametrize("asint", [False, True])
@pytest.mark.parametrize("lazybear", [False, True])
def test_existing_squeeze_keeps_SMA_bollinger_center(asint: bool, lazybear: bool) -> None:
    close = _PRICES
    frame = pl.DataFrame(
        {"close": close, "high": [value + 5 for value in close], "low": [value - 5 for value in close]}
    )
    options = dict(
        bb_length=3, kc_length=3, bb_std=2.0, mamode="ema", use_tr=False, mom_length=1, mom_smooth=2, asint=asint
    )
    sqz = ti.squeeze(**options, kc_scalar=0.52, lazybear=lazybear)
    pro = ti.squeeze_pro(**options, kc_scalar_wide=0.6, kc_scalar_normal=0.52, kc_scalar_narrow=0.45)
    result = frame.lazy().select(sqz, pro).collect()
    assert result.equals(frame.select(sqz, pro))
    converter = int if asint else bool
    for outer, expected in zip(result, [(0, 0, 1), (1, 0, 0, 0, 0)], strict=True):
        assert outer.struct.unnest().row(3)[1:] == tuple(converter(value) for value in expected)
        assert all(field.dtype == (pl.Int64 if asint else pl.Boolean) for field in _values(outer)[1:])


@pytest.mark.parametrize("dtype", [pl.Float32, pl.Float64, pl.Int64])
@pytest.mark.parametrize("ddof", [0, 1])
def test_default_bbands_preserves_native_eager_width_across_engines(dtype: pl.DataType, ddof: int) -> None:
    values = [row + 1 + row % 3 for row in range(64)]
    frame = pl.DataFrame({"close": pl.Series(values, dtype=dtype)})
    options = {"length": 5, "ddof": ddof, "talib": False}
    expr = ti.bbands("close", **options)
    price = pl.col("close")
    middle = ti.sma(price, length=5, talib=False)
    deviation = 2.0 * price.rolling_std(window_size=5, min_samples=5, ddof=ddof)
    lower, upper = middle - deviation, middle + deviation
    spread = upper - lower
    control = frame.select(
        lower.alias("lower"),
        middle.alias("middle"),
        upper.alias("upper"),
        (100.0 * spread / middle).alias("bandwidth"),
        ((price - lower) / spread).alias("percent"),
    )
    eager = frame.select(expr)
    for actual, expected in zip(eager.to_series().struct.unnest(), control, strict=True):
        assert actual.dtype == expected.dtype
        assert actual.equals(expected, check_names=False)
    query = frame.lazy().select(expr)
    assert query.collect_schema() == eager.schema
    for engine in ("in-memory", "auto", "streaming"):
        assert query.collect(engine=engine).equals(eager)


def test_default_bbands_keeps_finite_percent_on_cancellation_window() -> None:
    rng = Random(3)
    prices = [1.0 + rng.randrange(-10, 11) * math.ulp(1.0) for _ in range(64)]
    frame = pl.DataFrame({"close": prices})
    expression = ti.bbands("close", length=3, talib=False)
    assert pstdev(prices[39:42]) > 0.0
    eager = frame.select(expression).to_series()
    assert math.isfinite(eager.struct.field("BBP_3_2.0")[41])
    for engine in ("in-memory", "auto", "streaming"):
        assert frame.lazy().select(expression).collect(engine=engine).to_series().equals(eager)


@pytest.mark.parametrize("layout", ["null", "empty-null", "computed-null", "unknown"])
def test_native_sma_bbands_retains_nullable_and_unresolved_inputs(layout: str) -> None:
    size = 0 if layout == "empty-null" else 6
    if layout == "unknown":
        prices = [10, 8, 9, 15, 12, 16]
        source = pl.DataFrame({"close": pl.Series(prices, dtype=pl.Int16), "excluded": [b"x"] * size}).lazy()
        adjusted = pl.when(pl.lit(False)).then(pl.col("excluded") * 1).otherwise(pl.col("close"))
        source = source.with_columns(adjusted=adjusted)
        assert source.collect_schema()["adjusted"] == pl.Unknown
        price = pl.col("adjusted")
        reference_frame = source.select(pl.col("close").alias("price"))
    else:
        source = pl.Series("close", [None] * size, dtype=pl.Null).to_frame().lazy()
        price = pl.col("close") / 2.0 if layout == "computed-null" else pl.col("close")
        reference_frame = pl.Series("price", [None] * size, dtype=pl.Float64).to_frame().lazy()
    options = {"talib": False} if Imports["talib"] else {}
    query = source.select(ti.bbands(price, length=2, **options))
    assert query.collect_schema().names() == ["BBANDS_2_2.0"]
    expected = reference_frame.select(ti.bbands("price", length=2, **options)).collect(engine="in-memory")
    engines = ("in-memory",) if layout in ("unknown", "computed-null") else ("in-memory", "auto", "streaming")
    for engine in engines:
        actual = query.collect(engine=engine)
        assert actual.height == size
        assert actual.equals(expected)


@pytest.mark.parametrize("price, bandwidth", [(10.0, 0.0), (0.0, None)])
def test_default_one_bar_sma_uses_native_population_bands(price: float, bandwidth: float | None) -> None:
    """One observed close gives the same zero-spread bands on either backend."""
    frame = pl.DataFrame({"close": [price]})
    bands = _select(frame, ti.bbands("close", length=1), "_1_2.0")
    assert bands.struct.unnest().row(0) == (price, price, price, bandwidth, None)


@pytest.mark.parametrize("offset", [-2, 0, 2])
def test_one_bar_sma_keeps_native_gap_and_public_path_masks(offset: int) -> None:
    """Default, requested and mixed-case SMA routes preserve the forced-native struct."""
    frame = pl.DataFrame({"close": [10.0, -4.0, 0.0, None, float("nan"), 8.0]})
    expected = _select(frame, ti.bbands("close", length=1, talib=False, offset=offset), "_1_2.0")
    masks = [_mask(leaf) for leaf in _values(expected)]
    if offset == 0:
        assert expected.struct.unnest().rows()[:4] == [
            (10.0, 10.0, 10.0, 0.0, None),
            (-4.0, -4.0, -4.0, 0.0, None),
            (0.0, 0.0, 0.0, None, None),
            (None, None, None, None, None),
        ]
        assert masks == ["VVVNxV"] * 3 + ["VVNNxV", "NNNNxN"]
    else:
        padding = slice(None, offset) if offset > 0 else slice(offset, None)
        assert all(mask[padding] == "NN" for mask in masks)

    price = (pl.col("close") * 2 / 2).alias("price")
    study = ti.Study(name="one bar bands", ti=[dict(kind="bbands", length=1, offset=offset, mamode="SmA")])
    results = (
        _select(frame, ti.bbands("close", length=1, offset=offset), "_1_2.0"),
        _select(frame, ti.bbands(price, 1, 2.0, 0, True, offset), "_1_2.0"),
        _select(frame, ti.bbands("close", length=1, offset=offset, mamode="SmA"), "_1_2.0"),
        frame.ti.bbands(length=1, offset=offset, talib=True).to_series(),
        frame.ti.study(study, talib=True, errors="raise")[expected.name],
    )
    for result in results:
        assert result.equals(expected)
        assert [_mask(leaf) for leaf in _values(result)] == masks


@pytest.mark.parametrize(
    "period",
    [1, np.int32(1), np.int64(1), np.uint8(1), np.uint64(1)],
    ids=["python", "int32", "int64", "uint8", "uint64"],
)
@pytest.mark.parametrize(
    "ddof",
    [0, np.int32(0), np.int64(0), np.uint8(0), np.uint64(0)],
    ids=["python", "int32", "int64", "uint8", "uint64"],
)
@pytest.mark.parametrize("requested", [False, True])
def test_one_bar_sma_accepts_genuine_numpy_integer_counts(period, ddof, requested):
    """Both independent count slots accept all supported signed and unsigned scalars."""
    frame = pl.DataFrame({"close": [10.0]})
    bands = _select(frame, ti.bbands("close", length=period, ddof=ddof, talib=requested), "_1_2.0")
    assert bands.struct.unnest().row(0) == (10.0, 10.0, 10.0, 0.0, None)


@pytest.mark.parametrize(
    "length, ddof, native_error",
    [
        pytest.param(True, 0, None, id="length-python-bool"),
        pytest.param(np.bool_(True), 0, r"numpy\.bool\w*", id="length-numpy-bool"),
        pytest.param(1.0, 0, "float", id="length-python-float"),
        pytest.param(np.float64(1), 0, r"numpy\.float64", id="length-numpy-float"),
        pytest.param(np.timedelta64(1, "ns"), 0, r"numpy\.timedelta64", id="length-duration-ns"),
        pytest.param(np.timedelta64(1, "D"), 0, r"numpy\.timedelta64", id="length-duration-day"),
        pytest.param(1, False, None, id="ddof-python-bool"),
        pytest.param(1, np.bool_(False), r"numpy\.bool\w*", id="ddof-numpy-bool"),
        pytest.param(1, 0.0, "float", id="ddof-python-float"),
        pytest.param(1, np.float64(0), r"numpy\.float64", id="ddof-numpy-float"),
        pytest.param(1, np.timedelta64(0, "ns"), r"numpy\.timedelta64", id="ddof-duration-ns"),
    ],
)
@pytest.mark.parametrize("requested", [False, True])
def test_sma_one_bar_count_lookalikes_keep_parent_routes(length, ddof, native_error, requested):
    """A count lookalike in either slot retains its original phase and error or value."""
    frame = pl.DataFrame({"close": [10.0]})
    if requested and Imports["talib"]:
        expression = ti.bbands("close", length=length, ddof=ddof, talib=True)
        assert isinstance(expression, pl.Expr)
        if isinstance(length, np.timedelta64) and np.datetime_data(length.dtype)[0] == "D":
            with pytest.raises(TypeError, match=r"int\(\).*datetime\.timedelta"):
                frame.select(expression)
        else:
            with pytest.raises(Exception, match="TA_BAD_PARAM") as failure:
                frame.select(expression)
            assert type(failure.value) is Exception
    elif native_error is not None:
        with pytest.raises(TypeError, match=rf"'{native_error}' object cannot be interpreted as an integer"):
            ti.bbands("close", length=length, ddof=ddof, talib=requested)
    else:
        bands = _select(frame, ti.bbands("close", length=length, ddof=ddof, talib=requested), f"_{length}_2.0")
        assert bands.struct.unnest().row(0) == (10.0, 10.0, 10.0, 0.0, None)


@_NEEDS_C
def test_one_bar_sma_bypasses_only_its_direct_compiled_call(monkeypatch: pytest.MonkeyPatch) -> None:
    """The binding still owns SMA/2 and rejects invalid periods for the other C routes."""
    import talib

    frame = pl.DataFrame({"close": [10.0, 11.0]})
    actual_call = talib.BBANDS
    calls: list[tuple[int, float, float, int]] = []

    def spy(
        values: NDArray[np.float64], timeperiod: int, nbdevup: float, nbdevdn: float, matype: int
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        calls.append((timeperiod, nbdevup, nbdevdn, matype))
        return actual_call(values, timeperiod, nbdevup, nbdevdn, matype)

    monkeypatch.setattr(talib, "BBANDS", spy)
    frame.select(ti.bbands("close", length=2))
    bad_periods = [("sma", 0), ("sma", -1), ("sma", 100_001), ("ema", 1)]
    for mode, period in bad_periods:
        expression = ti.bbands("close", length=period, mamode=mode)
        with pytest.raises(Exception, match="TA_BAD_PARAM") as failure:
            frame.select(expression)
        assert type(failure.value) is Exception
    frame.select(ti.bbands("close", length=1, mamode="SMA"))
    assert calls == [(2, 2.0, 2.0, talib.MA_Type.SMA)] + [
        (period, 2.0, 2.0, getattr(talib.MA_Type, mode.upper())) for mode, period in bad_periods
    ]
