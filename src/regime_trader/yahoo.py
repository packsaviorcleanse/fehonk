# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Free public data: Yahoo Finance bars and FRED series (personal use).

Hourly: about two years only, so it demonstrates the pipeline. The spec's
3-year fit plus 2 years of walk-forward needs IBKR data.

Daily: SPY from 1993, ^VIX from 1990 and ^VIX3M from 2006, plus FRED
series by id. This is enough for daily regime research over several cycles
(docs/REGIME_VALUE.md). FRED serves only the last three years of the ICE
high-yield spreads, so the long credit series is Moody's Baa minus the
10-year Treasury (`BAA10Y`).
"""

from __future__ import annotations

import pandas as pd

from regime_trader.bars import COLUMNS, TIMEZONE, in_regular_hours


def normalize_yahoo(raw: pd.DataFrame, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """yfinance frame (single or multi-level columns) -> the bar schema, RTH
    only. With `now`, a bar that has not finished an hour by then is dropped:
    Yahoo, like IB, includes the bar still forming."""
    frame = raw.copy()
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = frame.columns.get_level_values(0)
    frame.columns = [str(c).lower() for c in frame.columns]
    index = pd.DatetimeIndex(frame.index)
    frame.index = (
        index.tz_localize("UTC").tz_convert(TIMEZONE) if index.tz is None else index.tz_convert(TIMEZONE)
    )
    frame = frame[in_regular_hours(pd.DatetimeIndex(frame.index))]
    frame = frame[list(COLUMNS)].astype(float).dropna()
    if now is not None:
        frame = frame[frame.index + pd.Timedelta(hours=1) <= now]
    return frame[frame["volume"] > 0]


def download_hourly(symbol: str, period: str = "730d") -> pd.DataFrame:
    import yfinance as yf

    raw = yf.download(symbol, period=period, interval="1h", progress=False, auto_adjust=False)
    return normalize_yahoo(raw, now=pd.Timestamp.now(tz=TIMEZONE))


def download_daily(symbols: list[str], start: str = "1993-01-01") -> pd.DataFrame:
    """Dividend-adjusted daily OHLCV with (field, symbol) columns, indexed at
    each session's 09:30 New York open, so `bar_of_day` and the feature
    pipeline treat each day as a one-bar session."""
    import yfinance as yf

    raw: pd.DataFrame = yf.download(symbols, start=start, interval="1d", progress=False, auto_adjust=True)
    raw.columns = pd.MultiIndex.from_tuples([(str(c[0]).lower(), str(c[1])) for c in raw.columns])
    days = pd.DatetimeIndex(raw.index).tz_localize(None).normalize()
    raw.index = days.tz_localize(TIMEZONE) + pd.Timedelta(hours=9, minutes=30)
    return raw


def download_fred(series: str) -> pd.Series:
    """One FRED series by id, from the public CSV endpoint (no key), daily dates."""
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"
    values = pd.read_csv(url, index_col=0, parse_dates=True).iloc[:, 0]
    return pd.to_numeric(values, errors="coerce").dropna().rename(series)
