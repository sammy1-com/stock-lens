# stock-lens

Anyone can draw a price chart that "predicts" the market. This tests a simple direction model walk-forward, charges trading costs, and shows it next to the baselines it has to beat.

![stock-lens](docs/screenshot.jpg)

## Run it

```
pip install -r requirements.txt
streamlit run app.py
```

- The model is refit every 21 days on past data only, so there is no peeking.
- Live tickers need internet (yfinance). Without it, use a CSV or the synthetic random walk, which has no signal and is a handy sanity check.
- The screenshot uses synthetic data. The live download was not tested where this was built. Not financial advice.
