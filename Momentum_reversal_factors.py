import pandas as pd
import  numpy as np
import matplotlib.pyplot as plt
import yfinance as yf
from pathlib import Path
from scipy.stats import norm
import plotly.graph_objects as go
from mpl_toolkits.mplot3d import Axes3D

#Download ETF price data

UNIVERSE = {
    "SPY": "US large-cap equity",
    "IWM": "US small-cap equity",
    "EFA": "Developed ex-US equity",
    "EEM": "Emerging-market equity",
    "IEF": "US Treasuries 7-10y",
    "TLT": "US Treasuries 20y+",
    "TIP": "US inflation-linked bonds",
    "LQD": "US investment-grade credit",
    "HYG": "US high-yield credit",
    "EMB": "EM hard-currency debt",
    "VNQ": "US listed real estate",
    "GLD": "Gold",
    "DBC": "Broad commodities"
} 
START = "2015-01-01"
END = "2026-12-12"
tickers = list(UNIVERSE)+["BIL", "^IRX"] 
print(tickers)
print(len(tickers))

raw= yf.download(tickers,start=START , end=END, auto_adjust=True, group_by="column")
price =raw["Close"]
prices = pd.DataFrame(price)
print (prices.head(10))
print(prices.shape)

print(prices.isna().sum())

print(prices.index.min(), prices.index.max())

# Calculate Daily and Monthly Returns
daily_returns = prices.pct_change(fill_method=None) # prevents pandas from automatically filling missing prices before calculating returns
print(daily_returns.head(10))
print(daily_returns.tail(10))
print(daily_returns.shape)

monthly_prices= prices.resample("ME").last()
monthly_prices = monthly_prices.iloc[:-1]
print(monthly_prices.head(10))
monthly_returns=monthly_prices.pct_change(fill_method=None)
print(monthly_returns.head(10))

#Calculate excess returns and volatility
irx = monthly_prices["^IRX"]
irx = irx.shift(1) #lag by a month
rf = irx/12/100

bil = monthly_returns["BIL"]
rf = rf.fillna(bil)
print(monthly_returns["BIL"].head(5))
print(rf.isna().sum())
print(rf.head(5))
#This output appears to show the risk free rate series after applying the one month lag and converting the IRX yield.

excess_returns =  monthly_returns[list(UNIVERSE)].sub(rf,axis=0)
print(excess_returns.tail(4))

daily_etf_returns = daily_returns[list(UNIVERSE)]

ewma_volatility = daily_etf_returns.ewm(com=60, min_periods=60).std()  #EWMA gives more weight to recent observations and progressively less weight to older observations

print(ewma_volatility.tail(15))
annual_vol = ewma_volatility*np.sqrt(252)

annual_vol = annual_vol.resample("ME").last() #Convert daily volatility into monthly volatility estimates

annual_vol = annual_vol.iloc[:-1] #output will still contain December 2026, which is incomplete.

print(annual_vol.tail(5))

#Calculate log excess returns
rf =rf.fillna(0.0)

log_excess_returns= np.log1p(excess_returns)
print(log_excess_returns.tail(5))

#Cross-sectional momentum (12–1)
momentum_12_1= log_excess_returns.rolling(11).sum()
momentum_12_1= momentum_12_1.shift(1)
print (momentum_12_1.loc["2026-11-30"].sort_values(ascending=False))
momentum_nov = momentum_12_1.loc["2026-11-30"].sort_values()

plt.figure(figsize=(10, 6))
momentum_nov.plot(kind="barh")
plt.title("Cross-Sectional Momentum (November 2026)")
plt.show()

#Cross-sectional momentum (5–1)
momentum_6_1= log_excess_returns.rolling(4).sum()
momentum_6_1= momentum_6_1.shift(1)

print (momentum_6_1.loc["2026-11-30"].sort_values(ascending=False))

momentum_nov_6_months = momentum_6_1.loc["2026-11-30"].sort_values()

plt.figure(figsize=(10, 6))
momentum_nov_6_months.plot(kind="barh")
plt.title("Cross-Sectional Momentum (November 2026 6 Months)")
plt.show()

#Time Series Momentum
momentum_12 = log_excess_returns.rolling(12).sum()
print(momentum_12.tail(5))

plt.figure(figsize=(12, 6))
momentum_12.plot(kind="line")
plt.title("12-Month Time-Series Momentum")
plt.show()

#Short Term Reversal
short_term_reversal= -log_excess_returns.shift(1)
print(short_term_reversal.tail(5))

plt.figure()
short_term_reversal.plot(kind="line")
plt.show()

#Long Term Reversal
long_term_reversal = log_excess_returns.rolling(48).sum()
long_term_reversal = long_term_reversal.shift(12)
print (long_term_reversal.tail(3))

plt.figure()
long_term_reversal.plot(kind="line")
plt.show()

#Portfolio construction and weights.
# 1. ranking
print(momentum_12_1.notna().sum(axis=1).tail())
rank_momentum = momentum_6_1.loc["2026-11-30"].sort_values(ascending=False)
print(rank_momentum)

# 2. Selecting
long_assets = rank_momentum.head(6)
print (long_assets)
short_assets = rank_momentum.tail(6)
print(short_assets)

    #assign equal weights
long_weights= pd.Series(1/len(long_assets), index = long_assets.index)
short_weights= pd.Series(-1/len(short_assets), index = short_assets.index)
weights = pd.concat ([ long_weights, short_weights])
print (weights)


portfolio_return = (weights * excess_returns).sum()
print(portfolio_return)

plt.figure()
portfolio_return.plot(kind="bar")
plt.show()

# Transaction cost
COST_BPS = 5.0

# Portfolio exposure
gross_exposure = weights.abs().sum()
net_exposure = weights.sum()

# Initial portfolio formation cost
COST_BPS = 5.0

turnover = gross_exposure
transaction_cost = turnover * COST_BPS / 10000

# Display results
print("Gross Exposure:", gross_exposure)
print("Net Exposure:", net_exposure)
print("Turnover:", turnover)
print("Transaction Cost:", transaction_cost)

exposure = pd.Series({
    "Gross Exposure": gross_exposure,
    "Net Exposure": net_exposure,
    "Turnover": turnover
})

plt.figure(figsize=(9, 5))
exposure.plot(kind="bar")

plt.title("Portfolio Exposure")
plt.ylabel("Exposure")
plt.xlabel("Metric")
plt.xticks(rotation=0)
plt.grid(axis="y")
plt.show()

