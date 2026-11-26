"""Publication delays and recurrence choices for the loaded optional core."""

from typing import Literal, Protocol, cast


class _LoadedCore(Protocol):
    __ta_version__: bytes

    def get_unstable_period(self, name: str, /) -> int: ...


class _Lookback(Protocol):
    @property
    def lookback(self) -> int: ...

    def set_parameters(self, parameters: dict[str, int], /) -> None: ...


class _AbstractModule(Protocol):
    def Function(self, name: str, /) -> _Lookback: ...


def retained_c_updates() -> bool:
    """Identify the C 0.8.1 recurrences in the previously pinned wheel."""
    import talib

    return cast(_LoadedCore, talib).__ta_version__.split(maxsplit=1)[0] == b"0.8.1"


def c_unstable_bars(name: Literal["EMA", "KAMA", "RSI"], period: int) -> int:
    """Resolve the configured publication delay on the selected binding."""
    import talib

    setting = cast(_LoadedCore, talib).get_unstable_period(name)
    if setting not in (getattr(talib, "UNSTABLE_AUTO_PREC_4", None), getattr(talib, "UNSTABLE_AUTO_PREC_8", None)):
        return setting

    from talib import abstract

    # Each query owns its parameterized function. The shipped abstract stub
    # omits this public factory and the mutable instance's lookback interface.
    function = cast(_AbstractModule, abstract).Function(name)
    function.set_parameters({"timeperiod": period})
    stable_lookback = period if name != "EMA" else period - 1
    if name == "KAMA" and period == 1:
        stable_lookback = 0
    return function.lookback - stable_lookback
