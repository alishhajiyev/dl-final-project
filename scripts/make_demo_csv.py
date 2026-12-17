"""Write docs/demo_returns.csv: SYNTHETIC daily returns of six made-up assets (one-factor model, fixed seed).

It only demonstrates the CSV input of the demo ("new input", any number of assets); it is not market data.
"""
import numpy as np
import pandas as pd

from src.config import ROOT

rng = np.random.default_rng(7)
days, names = 400, ["Banks", "Energy", "Telecom", "Retail", "Tech", "Gold"]
beta = np.array([1.1, 0.9, 0.7, 1.0, 1.4, 0.1])
vol = np.array([0.008, 0.012, 0.006, 0.009, 0.014, 0.009])
market = rng.normal(0.0004, 0.009, days)
returns = beta * market[:, None] + rng.normal(0, 1, (days, len(names))) * vol
df = pd.DataFrame(returns.round(5), columns=names, index=pd.bdate_range("2025-03-03", periods=days, name="date"))
df["RF"] = 0.00015
df.to_csv(ROOT / "docs" / "demo_returns.csv")
print(df.tail(3))
