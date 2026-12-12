# Bollinger Band center selection

`bbands(..., mamode="sma")` accepts a keyword-only moving-average selector
for the middle band. Names are case-insensitive. The six positional arguments
remain `close, length, std, ddof, talib, offset`. SMA stays the default and
retains its historical field names and routing.

The center is the selected moving average. The half-width is `std` times
the standard deviation of the complete trailing `length` window of raw
closes about its arithmetic mean. The lower and upper bands subtract and add
that half-width to the center. Bandwidth is `100 * (upper - lower) / center`.
Percent is `(close - lower) / (upper - lower)`.

## Dispatch and availability

| Selection | Calculation |
| --- | --- |
| `sma`, with direct TA-Lib eligible | Direct TA-Lib BBANDS uses the SMA center and population deviation. |
| `sma`, with native composition (including integer `length=1` and integer `ddof=0`) | Uses the historical BBANDS composition. Its center forwards `talib=False` to standalone SMA when `talib=False` is explicitly requested, while default `talib=True` (e.g. nonzero `ddof` or 1-bar length) retains TA-Lib SMA when installed. |
| TA-Lib installed and requested with `ddof=0`, for `ema`, `wma`, `dema`, `tema`, `trima`, `kama`, `mama` or `t3` | Direct TA-Lib BBANDS uses the selected center and population deviation. |
| Other eligible non-SMA selections | Uses the registered MA on Float64 closes with `talib=False` and a consecutive raw-close window for the deviation. |

The native dispatcher supports `dema`, `ema`, `fwma`, `hma`, `linreg`,
`midpoint`, `pwma`, `rma`, `sinwma`, `sma`, `ssf`, `swma`, `t3`,
`tema`, `trima`, `vidya` and `wma`. For example, `rma` uses native
composition even with `talib=True`. KAMA and MAMA as BBANDS centers require
the direct TA-Lib route. A nonzero `ddof` selects native composition.
New native variants require a positive integer period, with a period of at least
two for HMA's half-window and LINREG's linear fit, and an integer `ddof` from
0 to 255. If
`ddof >= length`, the width is undefined and the center follows its MA.

Native composition exposes the center whenever its own MA makes it
available. On a gap, the width-dependent fields follow the complete raw-close
window, with null gaps yielding null windows and NaN gaps yielding NaN
windows once full. Direct TA-Lib BBANDS uses a joint lookback for the fields.
For example, standalone TA-Lib MAMA starts at index 32 on a finite sample,
while TA-Lib BBANDS with `mamode="mama", length=50` starts at index 49.
This is the alignment of the existing C routine. With the EMA center,
an interior gap can leave its remaining C bands undefined.
[Pinned TA-Lib lookback implementation](https://github.com/TA-Lib/ta-lib/blob/v0.8.1/src/ta_func/ta_BBANDS.c#L95-L109)

Native bandwidth at a zero center and native percent at a zero spread are
null. The corresponding C values are NaN. Native offset padding is null
and direct C offset padding is NaN. Offsets preserve the ordered fields
and their names. New variants return Float64 leaves.

Squeeze and Squeeze Pro continue to use the default SMA-based Bollinger
center in their classification. In standard Squeeze and Squeeze Pro,
`mamode` selects the Keltner moving average and the momentum smoother.
LazyBear Squeeze uses the selected Keltner basis in a linear regression
over `kc_length` bars.

## Names and examples

Non-SMA results append `_ma<mode>` to the outer and all five leaf names.
Nonzero `ddof` adds `_ddof<n>` after that token. This lets EMA population
and sample bands and WMA bands coexist in one select, append or Study.

```python
import polars as pl
import polars_ti as ti

prices = pl.DataFrame({"close": [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]})
name = "BBANDS_3_2.0_maema_ddof1"
bands = prices.select(ti.bbands("close", length=3, mamode="ema", ddof=1))
first_center = bands.unnest(name)["BBM_3_2.0_maema_ddof1"][2]
assert abs(first_center - 7 / 3) < 1e-14
```

The historical SMA names omit MA and ddof tokens. To select two SMA
variants together, alias their outer structs. For flat output, use
`col_names` to name the individual fields.

```python
legacy_sma_bands = prices.select(
    ti.bbands("close", 3, 2.0, 0).alias("population_bands"),
    ti.bbands("close", 3, 2.0, 1).alias("sample_bands"),
)
assert legacy_sma_bands.columns == ["population_bands", "sample_bands"]
```
