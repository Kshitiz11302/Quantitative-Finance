import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
rng = np.random.default_rng() 
coin = [1,-1]
n_steps= 400
n_simulations= 1000
steps = rng.choice(coin, (n_simulations,n_steps))
walk = np.cumsum(steps, axis=1)
spread = walk.std(axis=0)
print(spread [[24,99,399]])
print(np.sqrt([25,100,400]))
var= spread**2
near = (abs(walk[:,99])<=100).mean()
print (var[99], near )
n = np.array ([25,4000])
print (n/37, np.sqrt(n))
days = 0.01*rng.choice(coin, (20000,1000))
yearly= 0.01* np.sqrt(252)
print (yearly,(abs(days.sum(1))))

plt.plot (walk.T )
plt.show()


