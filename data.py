"""Price loading: live from Yahoo (yfinance), a CSV you upload, or a synthetic random walk."""
import numpy as np
import pandas as pd


def load_live(ticker, years):
    import yfinance as yf

    df = yf.download(ticker, period=f"{years}y", auto_adjust=True, progress=False)
    if df is None or df.empty:
        raise ValueError(f"no data came back for '{ticker}'")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    out = pd.DataFrame({"close": df["Close"]})
    if "Volume" in df:
        out["volume"] = df["Volume"]
    out.index = pd.to_datetime(out.index).tz_localize(None)
    return out.dropna(subset=["close"])


def load_csv(file):
    """Needs a date column and a close column (any capitalisation, 'Adj Close' is fine)."""
    df = pd.read_csv(file)
    cols = {c.lower().strip(): c for c in df.columns}
    date_col = next((cols[k] for k in cols if k in ("date", "datetime", "time", "timestamp")), df.columns[0])
    close_col = next((cols[k] for k in ("adj close", "adj_close", "close", "price") if k in cols), None)
    if close_col is None:
        raise ValueError("couldn't find a 'close' column")
    out = pd.DataFrame({"close": pd.to_numeric(df[close_col], errors="coerce").values},
                       index=pd.to_datetime(df[date_col], errors="coerce"))
    if "volume" in cols:
        out["volume"] = pd.to_numeric(df[cols["volume"]], errors="coerce").values
    return out[out.index.notna()].sort_index().dropna(subset=["close"])


def synthetic(n=2200, seed=11):
    """A random walk with volatility clustering. There is nothing to predict in it, on purpose."""
    rng = np.random.default_rng(seed)
    vol = np.empty(n)
    vol[0] = 0.01
    shocks = rng.standard_normal(n)
    r = np.empty(n)
    for i in range(n):
        if i:
            vol[i] = np.sqrt(0.000002 + 0.08 * r[i - 1] ** 2 + 0.9 * vol[i - 1] ** 2)
        r[i] = 0.0004 + vol[i] * shocks[i]
    price = 100 * np.exp(np.cumsum(r))
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
    return pd.DataFrame({"close": price, "volume": rng.integers(8e5, 3e6, n).astype(float)}, index=idx)
