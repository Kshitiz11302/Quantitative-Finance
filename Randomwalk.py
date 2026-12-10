import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go

# Random number generator
rng = np.random.default_rng(42)

# Probability of heads
p = 0.5

# Number of tosses and simulations
n_toss = 4000
n_simulations = 1000

# Generate random coin tosses
heads = rng.random((n_simulations, n_toss)) < p

# Convert outcomes into P&L
steps = np.where(heads, 1, -1)

# Calculate cumulative account balance
initial_balance = 100
price = 100 + steps.cumsum(axis=1)

# Expected profit per toss
drift = p*(1) + (1-p)*(-1)

final = price[:,1]

win= (final>initial_balance).sum()
loss= (final<initial_balance).sum()

print ( drift, win,loss, final)

#identify best and worst
best = np.argmax(final)
best_path = final [best]
worst = np.argmin(final)
worst_path = final [worst]

plt.plot (price.T, alpha=0.15)
plt.plot(price[best], color="blue")
plt.plot(price[worst], color="yellow")
plt.xlabel("No. of toss")
plt.ylabel("Cumulative PnL")
plt.show()

fig = go.Figure()
for i in range(n_simulations):
    fig.add_trace(go.Scatter3d(x=np.arange(n_toss+1), y=np.full(n_toss+1,i+1), z= np.concatenate(([initial_balance],price[i])) ))

fig.update_layout(title="Random Walks of Fair Coin", scene=dict(xaxis_title="No. of Toss", yaxis_title="Simulations", zaxis_title= "Account Balance"))
fig.show()