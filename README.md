
# Multi-Input LSTM for Stock Price Forecasting  

---

## Overview
This repository contains my **Multi-Input LSTM** model for **stock price forecasting**, designed to explore how deep learning can enhance **financial risk assessment and short-term prediction**.

The project integrates **AI, quantitative finance, and data science**.  
It demonstrates how multi-branch sequence models can process market indicators and macro index data to forecast future prices across a portfolio of assets.

---

## Objectives
- Develop a **multi-input LSTM model** capable of learning from multiple financial feature sets.  
- Integrate **technical indicators** and **market index data** for richer temporal context.  
- Forecast **10-day ahead stock closing prices** for 100+ assets.  
- Evaluate predictive accuracy and directional consistency.  
- Showcase real-world use of **PyTorch**, **data engineering**, and **financial modeling**.

---

## Methodology

### **Data**
- Source: [Yahoo Finance](https://finance.yahoo.com) via `yfinance` API  
- Time Range: 2018-2025  
- Assets: 100+ U.S. stocks (AAPL, MSFT, TSLA, NVDA, AMZN, etc.)  
- Benchmark: S&P 500 (^GSPC)  

### **Feature Engineering**
| Category | Indicators |
|-----------|-------------|
| Moving Averages | MA5, MA10, MA20 |
| Momentum | RSI6, RSI12 |
| Oscillators | Stochastic %K, %D |
| Trend | MACD |
| Volatility | Rolling Std (Price, Volume) |
| Index | S&P 500 Close |

All features were scaled with `MinMaxScaler`, aligned by trading date, and segmented into 10-day sequences with an 11-day prediction horizon.

---

## 🏗️ Model Architecture
The MA-LSTM network consists of **four parallel LSTM branches**:

1. **Main price input** – closing price series  
2. **Technical Group A** – moving averages, bias, stochastic  
3. **Technical Group B** – RSI, MACD, Williams %R, volatility  
4. **Index input** – benchmark S&P 500 values  

Each branch processes sequential data independently.  
Their outputs are combined through a **trainable attention mechanism** that weights the relevance of each input stream.  
A fully connected layer produces the final 10-day price prediction.

**Framework:** PyTorch  
**Loss:** Mean Squared Error  
**Optimizer:** Adam (lr = 0.001)  
**Epochs:** 10 **Batch size:** 32  

---

## 📈 Results
Example 10-day forecast output:

| Stock | Predicted ($) | Last Close ($) | Change (%) |
|--------|----------------|----------------|-------------|
| AAPL | 228.45 | 222.30 | +2.77 |
| NVDA | 114.92 | 111.06 | +3.47 |
| MSFT | 438.11 | 431.80 | +1.46 |

Evaluation metrics:
- **RMSE** between predicted and actual closing prices  
- **Directional Accuracy** vs. baseline moving-average strategy  

The model effectively captured short-term trend directions across multiple assets.

---

## 🧠 Key Learnings
- Designed a **multi-branch neural network with attention** in PyTorch.  
- Improved understanding of **time-series feature engineering** for financial data.  
- Learned to balance model complexity and generalization on noisy market data.  
- Enhanced ability to **communicate AI results** through visual and written reports.

---

## 💡 Relevance to Applied AI
This project illustrates how applied AI techniques can support:
- **Financial forecasting and risk modelling**  
- **Automated decision support** systems  
- **Explainable AI** in quantitative finance  

---

## 🧰 Technologies Used
- **Python 3**, **PyTorch**, **pandas**, **NumPy**, **scikit-learn**, **ta**, **matplotlib**, **yfinance**  

---

## 📂 Repository Structure
```

├── MA-LSTM_Code.ipynb         # Main notebook (training + prediction)
└── README.md

````
## Next Steps
- Extend the model to include sentiment features from financial news and social media (NLP integration).
- Deploy model for real-time prediction using FastAPI or Streamlit.
- Extend Monte Carlo evaluation to multi-asset portfolio optimization.
