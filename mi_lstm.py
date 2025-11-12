import yfinance as yf
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
from sklearn.preprocessing import MinMaxScaler
import ta
import matplotlib.pyplot as plt
import warnings
import datetime
import time



stocks = [ 
    "AAPL", "MSFT", "TSLA", "NVDA", "AMZN", "GOOGL", "META", "AMD", "NFLX", "BAC",
    "JPM", "INTC", "BABA", "T", "XOM", "F", "WMT", "GE", "DIS", "KO",
    "PEP", "V", "MA", "PFE", "MRK", "NKE", "ORCL", "CRM", "UBER", "CVX",
    "QCOM", "ABNB", "SOFI", "PLTR", "SNAP", "PYPL", "TSM", "SHOP", "ADBE", "CSCO",
    "MCD", "GS", "SBUX", "BA", "WFC", "C", "LULU", "DKNG", "NVAX", "RIVN",
    "ROKU", "TQQQ", "QQQ", "SPY", "IWM", "ARKK", "TLT", "UCO", "SQQQ", "XLF",
    "XLE", "XLK", "XBI", "GDX", "GLD", "SLV", "BIDU", "ZM", "TWLO", "DDOG",
    "DOCU", "COIN", "HOOD", "CLF", "NIO", "LCID", "RBLX", "FUBO", "BBBY", "AFRM",
    "ALB", "VRTX", "AVGO", "PANW", "ENPH", "FSLR", "RUN", "MPWR", "TGT", "AMAT",
    "TXN", "INTU", "DELL", "MU", "COST", "HON", "LOW", "HD", "UPS", "FDX"
]

results = []

for stock in stocks:
    print(f"\nProcessing stock: {stock}")
    time.sleep(15)  # ⏳ delay to avoid hitting request limits
    try:
        today = datetime.date.today()
        df = yf.download(stock, start="2018-01-01", end=today)
        index_df = yf.download("^GSPC", start="2018-01-01", end=today)


        close_prices = df['Close'].iloc[:, 0]
        high_prices = df['High'].iloc[:, 0]
        low_prices = df['Low'].iloc[:, 0]
        volume_df = df['Volume'].iloc[:, 0]

        df['MA5'] = ta.trend.sma_indicator(close_prices, window=5)
        df['MA10'] = ta.trend.sma_indicator(close_prices, window=10)
        df['MA20'] = ta.trend.sma_indicator(close_prices, window=20)
        df['RSI6'] = ta.momentum.rsi(close_prices, window=6)
        df['RSI12'] = ta.momentum.rsi(close_prices, window=12)
        stoch = ta.momentum.StochasticOscillator(high_prices, low_prices, close_prices, window=9)
        df['K'] = stoch.stoch()
        df['D'] = stoch.stoch_signal()
        macd = ta.trend.MACD(close_prices)
        df['MACD'] = macd.macd_diff()
        df['WMS%R'] = ta.momentum.williams_r(high_prices, low_prices, close_prices, lbp=12)
        df['Bias_MA5'] = (close_prices - df['MA5']) / df['MA5']
        df['VOL1'] = close_prices.rolling(window=5).std()
        df['VOL2'] = volume_df.rolling(window=5).std()

        df = df.dropna().reset_index()
        index_df = index_df.loc[df['Date'].values].reset_index()

        # === Scaling ===
        scaled = pd.DataFrame(index=df.index)
        scalers = {}
        for col in ['Close', 'MA5', 'MA10', 'MA20', 'RSI6', 'RSI12', 'K', 'D', 'MACD', 'WMS%R', 'Bias_MA5', 'VOL1', 'VOL2']:
            scaler = MinMaxScaler()
            scaled[col] = scaler.fit_transform(df[[col]])
            scalers[col] = scaler
        index_scaler = MinMaxScaler()
        scaled['Index'] = index_scaler.fit_transform(index_df[['Close']])
        scalers['Index'] = index_scaler

        # === Sequence Creation ===
        def create_sequences(data, index_data, time_window=10, prediction_horizon=11):
            X_main, X_techA, X_techB, X_index, y = [], [], [], [], []
            for i in range(len(data) - time_window - prediction_horizon):
                end = i + time_window
                target = end + prediction_horizon - 1
                X_main.append(data[['Close']].iloc[i:end].values)
                X_techA.append(data[['MA5','MA10','MA20','Bias_MA5','K','D']].iloc[i:end].values)
                X_techB.append(data[['RSI6','RSI12','MACD','WMS%R','VOL1','VOL2']].iloc[i:end].values)
                X_index.append(index_data[['Index']].iloc[i:end].values)
                y.append(data['Close'].iloc[target])
            return (
                torch.tensor(np.array(X_main), dtype=torch.float32),
                torch.tensor(np.array(X_techA), dtype=torch.float32),
                torch.tensor(np.array(X_techB), dtype=torch.float32),
                torch.tensor(np.array(X_index), dtype=torch.float32),
                torch.tensor(np.array(y), dtype=torch.float32).unsqueeze(1)
            )

        X_main, X_techA, X_techB, X_index, y = create_sequences(scaled, scaled)

        dataset = TensorDataset(X_main, X_techA, X_techB, X_index, y)
        train_size = int(len(dataset) * 0.7)
        val_size = int(len(dataset) * 0.2)
        test_size = len(dataset) - train_size - val_size
        train_ds, val_ds, test_ds = random_split(dataset, [train_size, val_size, test_size])
        train_dl = DataLoader(train_ds, batch_size=32, shuffle=True)

        class MultiInputLSTM(nn.Module):
            def __init__(self, input_dims, lstm_dims=(4, 64), fc_dim=64, output_dim=1):
                super().__init__()
                self.lstm_main = nn.LSTM(input_dims['main'], lstm_dims[0], batch_first=True)
                self.lstm_techA = nn.LSTM(input_dims['techA'], lstm_dims[1], batch_first=True)
                self.lstm_techB = nn.LSTM(input_dims['techB'], lstm_dims[1], batch_first=True)
                self.lstm_index = nn.LSTM(input_dims['index'], lstm_dims[0], batch_first=True)
                self.attn_weights = nn.Parameter(torch.randn(4))
                self.fc = nn.Sequential(
                    nn.Linear(lstm_dims[0]*2 + lstm_dims[1]*2, fc_dim),
                    nn.ReLU(),
                    nn.Linear(fc_dim, output_dim)
                )

            def forward(self, main, techA, techB, index):
                _, (h_main, _) = self.lstm_main(main)
                _, (h_techA, _) = self.lstm_techA(techA)
                _, (h_techB, _) = self.lstm_techB(techB)
                _, (h_index, _) = self.lstm_index(index)
                concat = torch.cat([h_main[-1], h_techA[-1], h_techB[-1], h_index[-1]], dim=1)
                attn = torch.softmax(self.attn_weights, dim=0).unsqueeze(0)
                attn = attn.expand(concat.size(0), -1)
                attn_expanded = torch.cat([
                    attn[:, 0].unsqueeze(1).expand(-1, h_main[-1].size(1)),
                    attn[:, 1].unsqueeze(1).expand(-1, h_techA[-1].size(1)),
                    attn[:, 2].unsqueeze(1).expand(-1, h_techB[-1].size(1)),
                    attn[:, 3].unsqueeze(1).expand(-1, h_index[-1].size(1))
                ], dim=1)
                weighted_concat = concat * attn_expanded
                return self.fc(weighted_concat)

        model = MultiInputLSTM({'main':1, 'techA':6, 'techB':6, 'index':1})
        loss_fn = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)

        for epoch in range(10):
            model.train()
            for xb1, xb2, xb3, xb4, yb in train_dl:
                optimizer.zero_grad()
                out = model(xb1, xb2, xb3, xb4)
                loss = loss_fn(out, yb)
                loss.backward()
                optimizer.step()

        # === Prediction ===
        recent_main = scaled[['Close']].iloc[-10:].values
        recent_techA = scaled[['MA5', 'MA10', 'MA20', 'Bias_MA5', 'K', 'D']].iloc[-10:].values
        recent_techB = scaled[['RSI6', 'RSI12', 'MACD', 'WMS%R', 'VOL1', 'VOL2']].iloc[-10:].values
        recent_index = scaled[['Index']].iloc[-10:].values

        main_tensor = torch.tensor([recent_main], dtype=torch.float32)
        techA_tensor = torch.tensor([recent_techA], dtype=torch.float32)
        techB_tensor = torch.tensor([recent_techB], dtype=torch.float32)
        index_tensor = torch.tensor([recent_index], dtype=torch.float32)

        model.eval()
        with torch.no_grad():
            prediction = model(main_tensor, techA_tensor, techB_tensor, index_tensor)

        real_price = scalers['Close'].inverse_transform(prediction.numpy())[0][0]
        last_close = df['Close'].iloc[-1]
        change_percent = (real_price - last_close) / last_close * 100

        results.append((stock, round(real_price, 2), round(last_close, 2), round(change_percent, 2)))
        print(f">>> {stock}: Predicted ${real_price:.2f}, Last Close ${last_close:.2f} (+{change_percent:.2f}%)")

    except Exception as e:
        print(f"Failed processing {stock}: {e}")

# === Final Output ===
print("\n📈 Stocks in 11 days:")
for stock, pred, last, change in results:
    print(f"{stock}: Predicted ${pred} | Last ${last} | +{change}%")
