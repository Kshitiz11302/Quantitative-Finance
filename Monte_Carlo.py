import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import yfinance as yf

ticker= yf.Ticker ("AAPL")
bars = ticker.history (period="2y", interval="1d")
prices = pd.DataFrame(bars)
returns = prices["Close"].pct_change().dropna()
S0 = prices["Close"].iloc[-1]
sigma = returns.std()*np.sqrt(252)
r = 0.05

#Setting Simulation Parameters
T= 1
n_steps = 252
n_simulations = 1000
dt= T/n_steps

# Create array to store simulated prices
S_path = np.zeros((n_simulations, n_steps + 1))
#Set initial stock price for all simulations
S_path[:,0] =S0

# Monte Carlo simulation
for i in range (n_simulations):
    for t in range(1,n_steps+1):
        z= np.random.normal()
        S_path[i,t] = S_path[i,t-1]*np.exp((r-0.05*sigma**2)*dt + sigma*np.sqrt(dt)*z)





#2D graph
plt.figure(figsize=(12, 6))

for i in range(n_simulations):
    plt.plot(S_path[i])
    plt.title("AAPL Monte Carlo Simulation - 2D")
    plt.xlabel("Trading Days")
    plt.ylabel("Stock Price ($)")
    plt.grid(True)
plt.show()
#3D GRAPH 
figure= go.Figure()
for i in range (n_simulations):
    figure.add_trace(go.Scatter3d(x=np.arange(n_steps+1), y=np.full(n_steps + 1, i + 1), z=S_path[i], mode="lines",
        showlegend=False))

figure.update_layout (
    title="AAPL Monte Carlo Simulation - 3D",
    scene=dict(
        xaxis_title="Trading Days",
        yaxis_title="Simulation Number",
        zaxis_title="Stock Price ($)"
    )
)       
figure.show()