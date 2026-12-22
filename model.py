"""Features, a walk-forward backtest, and the numbers that go with it."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MODELS = {
    "Logistic regression": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=500)),
    "Gradient boosting": lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=120, random_state=0),
    "Random forest": lambda: RandomForestClassifier(n_estimators=150, min_samples_leaf=25, n_jobs=-1, random_state=0),
}


def rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0).rolling(n).mean()
    down = (-d.clip(upper=0)).rolling(n).mean()
    return 100 - 100 / (1 + up / down.replace(0, np.nan))


def features(df):
    c = df["close"]
    r = c.pct_change()
    X = pd.DataFrame(index=df.index)
    for k in (1, 2, 3, 5, 10):
        X[f"ret_{k}d"] = c.pct_change(k)
    X["ma5_vs_ma20"] = c.rolling(5).mean() / c.rolling(20).mean() - 1
    X["vol_10d"] = r.rolling(10).std()
    X["vol_ratio"] = r.rolling(5).std() / r.rolling(30).std()
    X["rsi_14"] = rsi(c)
    if "volume" in df and df["volume"].notna().any():
        X["volume_chg_5d"] = df["volume"].pct_change(5).replace([np.inf, -np.inf], np.nan)
    fwd = c.shift(-1) / c - 1  # the thing we try to call: next session's return
    return X, fwd


def walk_forward(X, fwd, make_model, min_train=500, step=21):
    """Refit every `step` days on everything seen so far, then predict the next `step` days."""
    proba = pd.Series(np.nan, index=X.index)
    for start in range(min_train, len(X), step):
        y = (fwd.iloc[:start] > 0).astype(int)
        if y.nunique() < 2:
            continue
        m = make_model().fit(X.iloc[:start], y)
        end = min(start + step, len(X))
        proba.iloc[start:end] = m.predict_proba(X.iloc[start:end])[:, 1]
    return proba


def max_drawdown(equity):
    return float((equity / equity.cummax() - 1).min())


def run(df, model_name, cost_bps=5, min_train=500):
    X, fwd = features(df)
    latest_row = X.iloc[[-1]]
    data = X.join(fwd.rename("fwd")).dropna()
    if len(data) < min_train + 60:
        raise ValueError(f"need at least {min_train + 60} usable days, got {len(data)}")
    make = MODELS[model_name]
    Xd, fd = data.drop(columns="fwd"), data["fwd"]
    p = walk_forward(Xd, fd, make, min_train).dropna()
    fd = fd.loc[p.index]
    pos = (p > 0.5).astype(float)
    cost = cost_bps / 10000
    strat = pos * fd - cost * (pos - pos.shift(1).fillna(0)).abs()
    equity = pd.DataFrame({
        "Model strategy": (1 + strat).cumprod(),
        "Buy and hold": (1 + fd).cumprod(),
    })

    up = fd > 0
    ret_1d = Xd.loc[p.index, "ret_1d"]
    metrics = {
        "accuracy": float(((p > 0.5) == up).mean()),
        "always_up": float(up.mean()),
        "same_as_yesterday": float(((ret_1d > 0) == up).mean()),
        "strategy_return": float(equity["Model strategy"].iloc[-1] - 1),
        "hold_return": float(equity["Buy and hold"].iloc[-1] - 1),
        "strategy_dd": max_drawdown(equity["Model strategy"]),
        "hold_dd": max_drawdown(equity["Buy and hold"]),
        "trades": int((pos.diff().abs() > 0).sum()),
        "in_market": float(pos.mean()),
        "days": int(len(p)),
        "start": p.index[0],
    }

    final = make().fit(Xd, data["fwd"] > 0)
    next_up = float(final.predict_proba(latest_row.fillna(Xd.median()))[0, 1])
    return metrics, equity, next_up
