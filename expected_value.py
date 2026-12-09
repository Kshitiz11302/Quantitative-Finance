import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go

rng = np.random.default_rng() 

# this line initializes a random number generator using NumPy's default random number generator. The rng object can be used to generate random numbers in a reproducible way, which is useful for simulations and stochastic processes.

p = 18/37 #red are 18 of 37
# this line calculates the probability of winning in European roulette, which is 18/37.

ev = p*1 + (1-p)*(-1) #expected value of a single bet on red in European roulette
# this line calculates the expected value of a single bet on red in European roulette. 

n_spins =1000
n_simulations=1000
spins = rng.random ((n_simulations, n_spins))

pnl = np.where(spins<p, 1,-1)
# this line simulates 1000 spins of the roulette wheel and calculates the profit and loss. np.where(condition, value_if_true, value_if_false)

paths= pnl.cumsum(axis=1)
final = paths [:,-1] #matrix where final values are stored


winner= (final>0).sum() 
casino = -pnl.sum()
per_bet = casino/pnl.size #pnl.size is same as n_simulations*n_spins.Both calculate the average casino profit per bet. pnl.size is simply a shorter way of getting the total number of bets.
#.size is a NumPy attribute that tells you the total number of elements in an array or matrix.
print (ev, winner, casino, per_bet)

#identify best and worst 
best = np.argmax(final) #It returns the index (position) of the maximum value in an array. 
best_pnl = final[best]
worst = np.argmin(final)
worst_pnl = final [worst]

#2d graph
plt.plot (paths.T , alpha=0.15) #.T means transpose. It switches the rows and columns
#- alpha=0 means completely transparent. alpha=1 means completely opaque.
# Highlight best and worst paths
plt.plot(paths[best], color="blue")
plt.plot(paths[worst], color="yellow")
plt.xlabel("No. of spins")
plt.ylabel("Cumulative PnL")
plt.show()

#hist
plt.hist (final)
plt.xlabel("No. of spins")
plt.ylabel("Cumulative PnL")
plt.show()