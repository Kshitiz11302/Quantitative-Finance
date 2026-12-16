
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from mpl_toolkits.mplot3d import Axes3D
from abc import ABC, abstractmethod
import yfinance as yf
from scipy.stats import norm
from datetime import date

# Download SPY historical data
ticker = yf.Ticker("SPY")
bars = ticker.history(period="4y", interval="1d")

prices = pd.DataFrame(bars)

# Calculate daily returns
returns = prices["Close"].pct_change().dropna()

# Remove missing closing prices
valid_prices = prices["Close"].dropna()

# Check data
print("Number of price observations:", len(valid_prices))
print("Latest closing prices:")
print(valid_prices.tail())

if valid_prices.empty:
    raise ValueError("No valid SPY historical price data returned")

if returns.empty:
    raise ValueError("Unable to calculate historical returns")

# Get latest available closing price
S0 = valid_prices.iloc[-1]

# Calculate annualised historical volatility
sigma = returns.std() * np.sqrt(252)

# Assumed risk-free rate
r = 0.05

print("Current SPY Price:", S0)
print("Historical Volatility:", sigma)

# Available expiration dates
expirations = ticker.options
print(expirations)

if not expirations:
    raise ValueError("No option expiration dates returned")

# Select second expiration
expiry = expirations[1]

# Download option chain
chain = ticker.option_chain(expiry)
call = chain.calls
put = chain.puts

# Find the strike closest to the current stock price
valid_calls = call.dropna(subset=["strike", "impliedVolatility"])

# Check if data is usable
if pd.isna(S0):
    raise ValueError("Stock price is missing")

if valid_calls.empty:
    raise ValueError("No valid call options returned by Yahoo Finance")

# Remove zero/negative iv
valid_calls = valid_calls[valid_calls["impliedVolatility"] > 0]

if valid_calls.empty:
    raise ValueError("No calls with positive implied volatility")

# Selecting the closest strike
idx = (valid_calls["strike"] - S0).abs().idxmin()
selected_call = valid_calls.loc[idx]

# Calculate the option's maturity
T = (date.fromisoformat(expiry) - date.today()).days / 365

if T <= 0:
    raise ValueError("Selected option must have a future expiration date")

# Display selected option details
print("Stock price:", S0)
print("Number of calls:", len(call))
print("Valid strikes:", len(valid_calls))
print("Selected Strike:", selected_call["strike"])
print("Implied Volatility:", selected_call["impliedVolatility"])
print("Time to Maturity:", T)


class EuropeanCall:
    def __init__(self, S, K, T, sigma, r):
        self.S = S
        self.K = K
        self.r = r
        self.T = T
        self.sigma = sigma
        self.option_type = "European Call"

    # Stock Price Property
    @property
    def S(self):
        return self.__S

    @S.setter
    def S(self, new_S):
        if new_S <= 0:
            raise ValueError("Invalid stock price")
        else:
            self.__S = new_S

    # Strike Price Property
    @property
    def K(self):
        return self.__K

    @K.setter
    def K(self, new_K):
        if new_K <= 0:
            raise ValueError("Invalid strike price")
        else:
            self.__K = new_K

    # Maturity Property
    @property
    def T(self):
        return self.__T

    @T.setter
    def T(self, new_T):
        if new_T <= 0:
            raise ValueError("Maturity must be positive")
        else:
            self.__T = new_T

    # Volatility Property
    @property
    def sigma(self):
        return self.__sigma

    @sigma.setter
    def sigma(self, new_sigma):
        if new_sigma <= 0:
            raise ValueError("Volatility must be positive")
        else:
            self.__sigma = new_sigma

    # Risk-Free Rate Property
    @property
    def r(self):
        return self.__r

    @r.setter
    def r(self, new_r):
        self.__r = new_r


# Create European Call Option
option = EuropeanCall(
    S=S0,
    K=selected_call["strike"],
    T=T,
    sigma=selected_call["impliedVolatility"],
    r=r
)

# Assessing Values
print("Option Stock Price:", option.S)
print("Option Strike Price:", option.K)


class PricingModel(ABC):

    @abstractmethod
    def price(self, option):
        pass


class BlackScholes(PricingModel):

    def price(self, option):
        S = option.S
        K = option.K
        r = option.r
        T = option.T
        sigma = option.sigma

        d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)

        # CDF of d1 and d2
        N1 = norm.cdf(d1)
        N2 = norm.cdf(d2)

        call_price = S * N1 - K * np.exp(-r * T) * N2

        return call_price


class MonteCarlo(PricingModel):

    def price(self, option):
        S = option.S
        K = option.K
        r = option.r
        T = option.T
        sigma = option.sigma

        n_simulations = 100000
        n_steps = 252

        #random variable generation
        Z= np.random.standard_normal ((n_simulations,n_steps))
        dt= T/n_steps

        daily_returns = (r- 0.5*sigma**2)*dt + (sigma*np.sqrt(dt))*Z
        #(r- 0.5*sigma**2)*dt - determinstic drift.  (sigma*np.srqt(dt))*Z- Random drift
        cumulative_returns = np.cumsum(daily_returns, axis=1)
        
        ST= S* np.exp(cumulative_returns)
        
        ST_final= ST [:,-1]
        
        payoff = np.maximum (ST_final -K,0 )
        call_price = np.exp(-r*T)*np.mean(payoff)
        return call_price,ST

        


bs = BlackScholes()
mc = MonteCarlo()

print("Black-Scholes Price:", bs.price(option))
print("Monte Carlo Price:", mc.price(option))

#Plotting for visual comparison
models =[ "BlackScholes", "MonteCarlo"]
prices =["bs_price","mc_price"]

plt.figure ()
plt.bar(models, prices)
plt.show()

plt.figure(figsize=(8, 5))
plt.plot(models, prices, marker="o", linewidth=2)
plt.title("Black-Scholes vs Monte Carlo Option Pricing")
plt.xlabel("Pricing Model")
plt.ylabel("Option Price")
plt.grid(alpha=0.3)

plt.show()

#heatmap
mc_price, ST = mc.price(option)
plt.figure(figsize=(12, 6))

plt.imshow(
    ST[:100, :].T,
    aspect="auto"
)

plt.colorbar(label="Stock Price")
plt.title("Monte Carlo Simulated Stock Price Heatmap")
plt.xlabel("Simulation Number")
plt.ylabel("Trading Day")

plt.show()

# Selecting 500 simulations
sample = ST[:500, :]
# Create coordinates
days = np.arange(sample.shape[1])
simulations = np.arange(sample.shape[0])
X,Y = np.meshgrid (days, simulations)

fig = plt.figure()
ax = fig.add_subplot(projection="3d")
surface = ax.plot_surface(X,Y,sample)

ax.set_title("3D Monte Carlo Stock Price Simulation")
ax.set_xlabel("Trading Days")
ax.set_ylabel("Simulation Number")
ax.set_zlabel("Stock Price")

plt.show()