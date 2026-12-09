import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from scipy.stats import norm
from scipy.optimize import minimize
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import yfinance as yf

# Download Apple historical data
ticker = yf.Ticker("AAPL")

stocks = ticker.history(period="2y", interval="1d")

prices = pd.DataFrame(stocks)

# Calculate daily returns
returns = prices["Close"].pct_change().dropna()

# Initial stock price
S0 = prices["Close"].iloc[-1]

# Initial annualised variance
V0 = returns.var() * 252

print("Apple Stock Price:", S0)
print("Initial Variance:", V0)

# Daily squared returns as a variance proxy
squared_returns = returns ** 2

# Estimate correlation between returns and changes in squared returns
rho_proxy = returns.corr(squared_returns.diff())

print("Estimated Correlation (rho):", rho_proxy)
print("Annualised variance:", V0)

#theta proxy using rolling variance
rolling_variance = (returns.rolling(20).var() * 252).dropna()
theta_proxy = rolling_variance.mean()
print("Estimated Theta:", theta_proxy)

# Calculate change in variance
delta_variance = rolling_variance.diff().dropna()

# Align current variance with its change
current_variance = rolling_variance.shift(1).dropna()

# Estimate regression slope
b = np.polyfit(current_variance, delta_variance, 1)[0] #polyfit is used to fit a linear regression model to the data, where b is the slope of the fitted line. This slope represents the relationship between the current variance and its change, which can be used to estimate the mean reversion speed (kappa) in the Heston model.

# Approximate kappa
kappa_proxy = -b * 252
print("Estimated Kappa Proxy:", kappa_proxy)

# Estimate volatility of variance
variance_std = delta_variance.std()

# Annualise the estimate
xi_proxy = variance_std * np.sqrt(252)

print("Estimated Xi Proxy:", xi_proxy)

# Heston model parameters
mu = 0.05

kappa = kappa_proxy
theta = theta_proxy
xi = xi_proxy
rho = rho_proxy

# Simulation settings
T = 1
n_steps = 252
dt = T / n_steps

# Create arrays
S = np.zeros(n_steps + 1)
V = np.zeros(n_steps + 1)

S[0] = S0
V[0] = V0

# Simulate stock price and variance
for t in range(1, n_steps + 1):

    z1 = np.random.normal()
    z2 = np.random.normal()

    dW_S = np.sqrt(dt) * z1
    dW_V = np.sqrt(dt) * (
        rho * z1 + np.sqrt(1 - rho**2) * z2
    )

    v = max(V[t-1], 0)

    S[t] = S[t-1] * np.exp(
        (mu - 0.5 * v) * dt + np.sqrt(v) * dW_S
    )

    V[t] = max(
        V[t-1] + kappa * (theta - v) * dt
        + xi * np.sqrt(v) * dW_V,
        0
    )

print("Simulated Final Stock Price:", S[-1])

fig = go.Figure()

fig.add_trace(go.Scatter3d(
   x=np.arange(n_steps + 1),
    y=V,
    z=S,
    mode="lines",
    name="Simulated AAPL Price"
))

fig.update_layout(
    title="Simulated AAPL Stock Price using the Heston Model",
      scene=dict(
    xaxis_title="Trading Days",
        yaxis_title="Variance",
        zaxis_title="Stock Price ($)"
   
))

fig.show()

S = np.zeros(n_steps + 1)
V = np.zeros(n_steps + 1)

n_simulations = 10000
S_path = np.zeros((n_simulations, n_steps + 1))
V_path = np.zeros((n_simulations, n_steps + 1))

for i in range(n_simulations):
    S_path[i, 0] = S0
    V_path[i, 0] = V0
    for t in range(1, n_steps + 1):

        z1 = np.random.normal()
        z2 = np.random.normal()

        dW_S = np.sqrt(dt)*z1
        dW_V = np.sqrt(dt)*(rho*z1 + np.sqrt(1-rho**2)*z2)
        v= max(V_path[i,t-1],0)
        S_path[i, t] = S_path[i,t-1] * np.exp( (mu-0.05*v)*dt +np.sqrt(v)*dW_S)
        V_path[i, t] = max(V_path[i,t-1] + kappa*(theta-v)*dt + xi*np.sqrt(v)*dW_V,0)
       

fig = go.Figure()
for i in range(n_simulations):
    fig.add_trace(go.Scatter3d( x=np.arange(n_steps+1), y= V_path[i], z=S_path[i], mode="lines", name=f"Simulation {i+1}"))

fig.update_layout(title="Simulated AAPL Stock Price Paths using the Heston Model", scene=dict(xaxis_title="Trading Days", yaxis_title="Variance", zaxis_title="Stock Price ($)"))
fig.show()