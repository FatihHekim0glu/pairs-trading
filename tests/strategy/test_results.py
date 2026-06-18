"""Validation tests for the frozen result dataclasses in the strategy package.

These cover the ``__post_init__`` guards that protect downstream consumers:
every documented invariant on :class:`StrategyConfig` and
:class:`SignalDiagnostics` should raise :class:`InputError` when violated, and
a well-formed construction should pass cleanly.
"""

from __future__ import annotations

import pandas as pd
import pytest

from pairs._exceptions import InputError
from pairs.strategy import SignalDiagnostics, StrategyConfig


def test_strategy_config_defaults_are_valid() -> None:
    cfg = StrategyConfig()
    assert cfg.z_entry == 2.0
    assert cfg.z_exit == 0.5
    assert cfg.z_stop == 3.0
    assert cfg.sizing == "dollar_neutral"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"z_entry": 0.0},
        {"z_entry": -1.0},
        {"z_exit": -0.1},
        {"z_exit": 2.0, "z_entry": 2.0},  # z_exit must be strictly < z_entry
        {"z_stop": 2.0, "z_entry": 2.0},  # z_stop must be strictly > z_entry
        {"z_stop": 1.0},  # z_stop below z_entry
        {"time_stop_bars": 0},
        {"time_stop_bars": -5},
        {"half_life": 0.0},
        {"half_life": -3.0},
        {"sizing": "market_neutral"},  # not in the allowed set
        {"capital": 0.0},
        {"capital": -100.0},
    ],
)
def test_strategy_config_rejects_bad_params(kwargs: dict[str, object]) -> None:
    with pytest.raises(InputError):
        StrategyConfig(**kwargs)


def test_strategy_config_accepts_optional_none() -> None:
    cfg = StrategyConfig(time_stop_bars=None, half_life=None)
    assert cfg.time_stop_bars is None
    assert cfg.half_life is None


def _bool_series(index: pd.Index, value: bool = False) -> pd.Series:
    return pd.Series([value] * len(index), index=index)


def test_signal_diagnostics_well_formed() -> None:
    idx = pd.RangeIndex(4)
    positions = pd.Series([0, -1, -1, 0], index=idx)
    diag = SignalDiagnostics(
        positions=positions,
        entries=_bool_series(idx),
        exits=_bool_series(idx),
        stops=_bool_series(idx),
        time_stops_triggered=_bool_series(idx),
        blacklist_exits=_bool_series(idx),
    )
    assert diag.positions.equals(positions)


def test_signal_diagnostics_rejects_non_series_flag() -> None:
    idx = pd.RangeIndex(3)
    positions = pd.Series([0, 1, 0], index=idx)
    with pytest.raises(InputError, match="entries must be a pandas Series"):
        SignalDiagnostics(
            positions=positions,
            entries=[False, False, False],  # type: ignore[arg-type]
            exits=_bool_series(idx),
            stops=_bool_series(idx),
            time_stops_triggered=_bool_series(idx),
            blacklist_exits=_bool_series(idx),
        )


def test_signal_diagnostics_rejects_misaligned_index() -> None:
    idx = pd.RangeIndex(3)
    positions = pd.Series([0, 1, 0], index=idx)
    wrong = pd.Series([False, False], index=pd.RangeIndex(2))
    with pytest.raises(InputError, match="index must match"):
        SignalDiagnostics(
            positions=positions,
            entries=wrong,
            exits=_bool_series(idx),
            stops=_bool_series(idx),
            time_stops_triggered=_bool_series(idx),
            blacklist_exits=_bool_series(idx),
        )
