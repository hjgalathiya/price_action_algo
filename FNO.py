import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ================= CONFIG =================
TOTAL_CAPITAL = 100000
CAPITAL_PER_STOCK_PCT = 0.30
TARGET_PCT = 0.02
STOPLOSS_PCT = 0.02
RISK_FREE_RATE = 0.0

# ================= FNO STOCK LIST =================
FNO_STOCKS = [
    "ACC.NS","ADANIENT.NS","ADANIPORTS.NS","ALKEM.NS","AMBUJACEM.NS",
    "APOLLOHOSP.NS","APOLLOTYRE.NS","ASHOKLEY.NS","ASIANPAINT.NS","ASTRAL.NS",
    "ATUL.NS","AUBANK.NS","AUROPHARMA.NS","AXISBANK.NS","BAJAJ-AUTO.NS",
    "BAJAJFINSV.NS","BAJFINANCE.NS","BALKRISIND.NS","BALRAMCHIN.NS",
    "BANDHANBNK.NS","BANKBARODA.NS","BATAINDIA.NS","BEL.NS","BERGEPAINT.NS",
    "BHARATFORG.NS","BHARTIARTL.NS","BHEL.NS","BIOCON.NS","BOSCHLTD.NS",
    "BPCL.NS","BRITANNIA.NS","BSOFT.NS","CANBK.NS","CANFINHOME.NS",
    "CHAMBLFERT.NS","CHOLAFIN.NS","CIPLA.NS","COALINDIA.NS","COFORGE.NS",
    "COLPAL.NS","CONCOR.NS","COROMANDEL.NS","CROMPTON.NS","CUB.NS",
    "CUMMINSIND.NS","DABUR.NS","DALBHARAT.NS","DEEPAKNTR.NS","DIVISLAB.NS",
    "DIXON.NS","DLF.NS","DRREDDY.NS","EICHERMOT.NS","ESCORTS.NS",
    "EXIDEIND.NS","FEDERALBNK.NS","GAIL.NS","GLENMARK.NS","GMRINFRA.NS",
    "GNFC.NS","GODREJCP.NS","GODREJPROP.NS","GRANULES.NS","GRASIM.NS",
    "GUJGASLTD.NS","HAL.NS","HAVELLS.NS","HCLTECH.NS","HDFCAMC.NS",
    "HDFCBANK.NS","HDFCLIFE.NS","HEROMOTOCO.NS","HINDALCO.NS",
    "HINDPETRO.NS","HINDUNILVR.NS","ICICIBANK.NS","ICICIGI.NS",
    "ICICIPRULI.NS","IDEA.NS","IDFC.NS","IDFCFIRSTB.NS","IEX.NS",
    "IGL.NS","INDHOTEL.NS","INDIACEM.NS","INDIGO.NS","INDUSINDBK.NS",
    "INFY.NS","INTELLECT.NS","IOC.NS","IPCALAB.NS","IRCTC.NS",
    "ITC.NS","JINDALSTEL.NS","JSWENERGY.NS","JSWSTEEL.NS","JUBLFOOD.NS",
    "KOTAKBANK.NS","LALPATHLAB.NS","LAURUSLABS.NS","LICHSGFIN.NS",
    "LT.NS","LTIM.NS","LTTS.NS","LUPIN.NS","M&M.NS","M&MFIN.NS",
    "MANAPPURAM.NS","MARICO.NS","MARUTI.NS","MCDOWELL-N.NS","MCX.NS",
    "METROPOLIS.NS","MFSL.NS","MGL.NS","MOTHERSON.NS","MPHASIS.NS",
    "MRF.NS","MUTHOOTFIN.NS","NAM-INDIA.NS","NATIONALUM.NS","NAUKRI.NS",
    "NAVINFLUOR.NS","NESTLEIND.NS","NMDC.NS","NTPC.NS","OBEROIRLTY.NS",
    "ONGC.NS","PAGEIND.NS","PEL.NS","PERSISTENT.NS","PETRONET.NS",
    "PFIZER.NS","PIDILITIND.NS","PIIND.NS","PNB.NS","POLYCAB.NS",
    "POWERGRID.NS","PVRINOX.NS","RAIN.NS","RAMCOCEM.NS","RECLTD.NS",
    "RELIANCE.NS","SAIL.NS","SBICARD.NS","SBILIFE.NS","SBIN.NS",
    "SHREECEM.NS","SIEMENS.NS","SRF.NS","SUNPHARMA.NS","SUNTV.NS",
    "SYNGENE.NS","TATACHEM.NS","TATACOMM.NS","TATACONSUM.NS",
    "TATAMOTORS.NS","TATAPOWER.NS","TATASTEEL.NS","TCS.NS","TECHM.NS",
    "TITAN.NS","TORNTPHARM.NS","TORNTPOWER.NS","TRENT.NS",
    "TVSMOTOR.NS","UBL.NS","ULTRACEMCO.NS","UPL.NS","VEDL.NS",
    "VOLTAS.NS","WIPRO.NS","ZEEL.NS","ZYDUSLIFE.NS"
]

# ================= BACKTEST =================
results = []
equity = TOTAL_CAPITAL

for symbol in FNO_STOCKS:
    df = yf.download(symbol, interval="15m", period="60d", progress=False)
    if df.empty:
        continue

    df = df.reset_index()
    df["Date"] = df["Datetime"].dt.date

    for date, day_data in df.groupby("Date"):
        if len(day_data) < 5:
            continue

        first_high = float(day_data.iloc[0]["High"])
        capital_per_trade = TOTAL_CAPITAL * CAPITAL_PER_STOCK_PCT

        for i in range(1, len(day_data)):
            close_price = float(day_data.iloc[i]["Close"])
            if close_price > first_high:
                entry = close_price
                qty = int(capital_per_trade // entry)
                if qty == 0:
                    break

                target = entry * (1 + TARGET_PCT)
                stop = entry * (1 - STOPLOSS_PCT)

                for j in range(i + 1, len(day_data)):
                    price = float(day_data.iloc[j]["Close"])
                    if price >= target or price <= stop:
                        pnl = (price - entry) * qty
                        equity += pnl
                        results.append([symbol, date, entry, price, qty, pnl, equity])
                        break
                break

# ================= RESULTS =================
df = pd.DataFrame(results, columns=["Stock","Date","Entry","Exit","Qty","PnL","Equity"])

if df.empty:
    print("No trades executed")
    exit()

returns = df["PnL"] / TOTAL_CAPITAL
win_rate = (df["PnL"] > 0).mean() * 100
profit_factor = df[df["PnL"] > 0]["PnL"].sum() / abs(df[df["PnL"] < 0]["PnL"].sum())
expectancy = (win_rate/100)*df[df["PnL"]>0]["PnL"].mean() - (1-win_rate/100)*abs(df[df["PnL"]<0]["PnL"].mean())
sharpe = np.sqrt(252) * (returns.mean() / returns.std())

df["Peak"] = df["Equity"].cummax()
df["DrawdownPct"] = (df["Equity"] - df["Peak"]) / df["Peak"]

max_dd = df["DrawdownPct"].min() * 100
cagr = (df["Equity"].iloc[-1] / TOTAL_CAPITAL) ** (252/len(df)) - 1
calmar = cagr / abs(max_dd/100)

# ================= SAVE CSV FILES =================
df.to_csv("fno_backtest_trades.csv", index=False)

summary_df = pd.DataFrame([{
    "Total Trades": len(df),
    "Win Rate (%)": round(win_rate,2),
    "Profit Factor": round(profit_factor,2),
    "Expectancy (₹)": round(expectancy,2),
    "Sharpe Ratio": round(sharpe,2),
    "Max Drawdown (%)": round(max_dd,2),
    "Calmar Ratio": round(calmar,2),
    "Final Equity (₹)": round(df["Equity"].iloc[-1],2)
}])

summary_df.to_csv("fno_backtest_summary.csv", index=False)

# ================= PRINT METRICS =================
print("\n===== STRATEGY METRICS =====")
print(summary_df.to_string(index=False))

# ================= PLOTS =================
plt.figure()
plt.plot(df["Equity"])
plt.title("Equity Curve")
plt.show()

plt.figure()
plt.plot(df["DrawdownPct"] * 100)
plt.title("Drawdown (%)")
plt.show()

plt.figure()
plt.bar(range(len(df)), df["PnL"])
plt.title("Trade-wise PnL")
plt.show()

plt.figure()
plt.plot((df["Equity"] / TOTAL_CAPITAL - 1) * 100)
plt.title("Cumulative Returns (%)")
plt.show()
