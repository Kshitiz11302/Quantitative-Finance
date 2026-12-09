
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from scipy.stats import norm
from scipy.optimize import minimize
import matplotlib.pyplot as plt
import plotly.graph_objects as go


# Simplified Heston model
def simulate_heston(S0, V0, T, n_steps=1000,
                    mu=0.03, kappa=0.1, theta=0.02,
                    xi=0.3, rho=-0.7):

    dt = T / n_steps

    S_t = np.zeros(n_steps + 1)
    V_t = np.zeros(n_steps + 1)

    S_t[0] = S0
    V_t[0] = V0

    for t in range(1, n_steps + 1):

        z1 = np.random.normal()
        z2 = np.random.normal()

        dW_S = np.sqrt(dt) * z1
        dW_V = np.sqrt(dt) * (
            rho * z1 + np.sqrt(1 - rho**2) * z2
        )

        v = max(V_t[t-1], 0)

        S_t[t] = S_t[t-1] * np.exp(
            (mu - 0.5 * v) * dt + np.sqrt(v) * dW_S
        )

        V_t[t] = max(
            V_t[t-1] + kappa * (theta - v) * dt
            + xi * np.sqrt(v) * dW_V,
            0
        )

    return S_t, V_t


# Simulate stock price and variance
S_t, V_t = simulate_heston(100, 0.04, 1)

print(S_t)
print(V_t)


# Plot stock price
plt.plot(S_t)
plt.title("Simulated Stock Price")
plt.xlabel("Time Steps")
plt.ylabel("Stock Price")
plt.show()


# Plot variance
plt.plot(V_t)
plt.title("Simulated Variance")
plt.xlabel("Time Steps")
plt.ylabel("Variance")
plt.show()


# Multiple simulations
n_simulations = 100
n_steps = 1000

S_paths = np.zeros((n_simulations, n_steps + 1))
V_paths = np.zeros((n_simulations, n_steps + 1))

for i in range(n_simulations):
    S_paths[i], V_paths[i] = simulate_heston(
        100, 0.04, 1, n_steps=n_steps
    )


# 3D Plotly surface
fig = go.Figure(data=[go.Surface(
    z=S_paths
)])

fig.update_layout(
    title="Heston Model: Simulated Stock Price Paths",
    scene=dict(
        xaxis_title="Time Steps",
        yaxis_title="Simulation Number",
        zaxis_title="Stock Price"
    ),
    width=900,
    height=700
)

fig.show()
