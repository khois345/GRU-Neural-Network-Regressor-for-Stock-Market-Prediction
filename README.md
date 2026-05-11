# Stock Prediction GRU (Mini Project 2 CS5990)

## Overview

This mini project implements a **Gated Recurrent Unit (GRU)** neural network regressor to predict the next-day closing price of multiple US stocks and ETFs, using a sliding window of past **OHLC (Open, High, Low, Close)** prices.

The model architecture follows the paper:

> Rahman, M.O., Hossain, M.S., Junaid, T.S., Forhad, M.S.A., & Hossen, M.K. (2019). *Predicting Prices of Stock Market using Gated Recurrent Units (GRUs) Neural Networks*. IJCSNS International Journal of Computer Science and Network Security, 19(1), 213–222. https://www.researchgate.net/publication/331385031_Predicting_Prices_of_Stock_Market_using_Gated_Recurrent_Units_GRUs_Neural_Networks

Two notable design choices from the paper are replicated:

1. **Four input features (OHLC)** — instead of Close alone, each time step receives Open, High, Low, and Close, giving the GRU richer intraday context.
2. **Sigmoid activation in the GRU** — replacing the standard tanh. Since MinMax-scaled stock prices live in [0, 1], the sigmoid output range matches the data range more naturally than tanh's [−1, 1].

Architecture: `GRU(128, sigmoid) → Dense(1)`, trained with Adam and MSE loss, using EarlyStopping on validation loss.

### Tickers used

The notebook trains a separate GRU per ticker across **5 sectors + 2 broad-market ETFs**:

| Ticker | Type   | Sector / Role                       |
|--------|--------|-------------------------------------|
| SPY    | ETF    | S&P 500 — broad market benchmark    |
| QQQ    | ETF    | Nasdaq 100 — tech-heavy index       |
| AAPL   | Stock  | Technology                          |
| MSFT   | Stock  | Technology                          |
| AMZN   | Stock  | Consumer Discretionary              |
| JPM    | Stock  | Financials                          |
| XOM    | Stock  | Energy                              |
| JNJ    | Stock  | Healthcare                          |

### Differences from Mini Project 1 (MLP)

| Aspect            | Mini Project 1 (MLP)                          | Mini Project 2 (GRU)                       |
|-------------------|-----------------------------------------------|--------------------------------------------|
| Architecture      | MLP (Flatten → Dense 128 → Dense 64 → Dense 1) | GRU(128, sigmoid) → Dense(1)              |
| Input features    | Close only                                    | Open, High, Low, Close (OHLC)              |
| Stocks            | SPY only                                      | SPY, QQQ, AAPL, MSFT, AMZN, JPM, XOM, JNJ  |
| Temporal modeling | None (window flattened to vector)             | Sequential hidden state across time steps  |

## Setup Instructions

Download the Kaggle dataset **"Huge Stock Market Dataset"** by Boris Marjanovic and unzip it to a location of your choice:
https://www.kaggle.com/datasets/borismarjanovic/price-volume-data-for-all-us-stocks-etfs

After unzipping, the folder should contain `Stocks/` and `ETFs/` subfolders.

### Prerequisites

- Conda environment manager installed (Miniconda also works)
- Python 3.10.19+
- Jupyter Notebook (VS Code Jupyter extension is preferred)
- The Kaggle dataset above, unzipped

### Before running the code

**Important:** Run the `setup.sh` script before executing any cells in the notebook. Visual Studio Code is highly recommended, as the model was developed using it. Other IDEs may produce unforeseen issues.

1. **Run the setup script:**
    ```bash
    bash setup.sh
    ```
    This installs all required dependencies (TensorFlow, PyTorch, NumPy, Pandas, scikit-learn, Matplotlib, Jupyter) and configures your environment.

2. **Activate the Conda environment:**
    The setup script creates a Conda environment named `stock_pred_env`. Activate it with:
    ```bash
    conda activate stock_pred_env
    ```

3. **Set the dataset path in the notebook:**
    Open `mini_project_2_GRU.ipynb` and update the `DATASET_ROOT` variable in the data-loading cell to point to the folder where you unzipped the Kaggle dataset (the folder containing `Stocks/` and `ETFs/`):
    ```python
    DATASET_ROOT = "/path/to/your/stock_prediction_dataset"
    ```

4. **Run the notebook:**
    Open `mini_project_2_GRU.ipynb` in Jupyter (or VS Code) and run all cells in order. The notebook will:
    - Load OHLC data for each ticker
    - Split each series 80/20 (time-ordered) and MinMax-scale it
    - Build sliding-window samples (`N_DAYS = 5` by default)
    - Train a separate GRU per ticker with EarlyStopping
    - Plot actual vs. predicted prices, training/validation loss curves, and prediction error over time
    - Report RMSE/MAE per ticker

Model checkpoints are saved to a `models/` directory as `gru_<ticker>_best.weights.h5`.

### Troubleshooting

If you encounter issues, ensure:

- Conda is properly installed
- You have run `setup.sh` from the project root
- The `stock_pred_env` environment is activated before launching Jupyter
- `DATASET_ROOT` points to the folder containing `Stocks/` and `ETFs/` (not one level above or below)
- If dependencies fail to install on your system, refer to `setup.sh` and adjust versions to match your platform (CUDA availability, OS, etc.)
