# Stock Price Forecaster using LSTM

This project implements a stock price prediction model using a Long Short-Term Memory (LSTM) neural network. The model is designed to forecast the future closing prices of a given stock for a specified period (in this case, 7 days into the future) based on its historical price and volume data.

The entire workflow—from fetching live data using `yfinance` to building, training, and evaluating the LSTM model with TensorFlow/Keras—is contained within the accompanying Jupyter Notebook.

## Key Features & Methodology

-   **Live Data Integration:** Automatically downloads the latest historical stock data using the `yfinance` library.
-   **Multi-Feature Input:** The model is trained not just on the closing price but on a sequence of multiple features (`Open`, `High`, `Low`, `Close`, `Volume`) to capture more complex market dynamics.
-   **Sequence-to-Sequence Forecasting:** It is structured as a sequence-to-sequence model, taking a sequence of past data (7 days) to predict a sequence of future data (7 days).
-   **LSTM Architecture:** Utilizes a stacked LSTM architecture with Dropout layers for regularization to prevent overfitting.
-   **Comprehensive Evaluation:** The model's performance is evaluated using multiple standard regression metrics:
    -   Mean Squared Error (MSE)
    -   Root Mean Squared Error (RMSE)
    -   Mean Absolute Error (MAE)
    -   Mean Absolute Percentage Error (MAPE)
-   **Visualization:** Generates plots for the model's training/validation loss and compares the predicted prices against the actual prices for the test set.

## Tech Stack

-   **Python 3**
-   **TensorFlow & Keras:** For building and training the LSTM model.
-   **yfinance:** For downloading historical stock market data.
-   **Pandas & NumPy:** For data manipulation and numerical operations.
-   **Scikit-learn:** For data preprocessing (MinMaxScaler).
-   **Matplotlib:** For creating visualizations.

---

## Model Performance

The model was trained for 50 epochs on historical data for the stock symbol **`TTKOM.IS`** (Türk Telekom). The evaluation was performed on the last 60 trading days, forecasting 7 days into the future at each step.

### Evaluation Metrics (for the next-day prediction)

| Metric | Value  |
|--------|--------|
| **MSE**    | 5.9035 |
| **RMSE**   | 2.4297 |
| **MAE**    | 1.7335 |
| **MAPE**   | 3.94%  |

The MAPE of **3.94%** indicates that, on average, the next-day prediction is within 3.94% of the actual closing price, which is a strong result for a volatile financial time series. As expected, the prediction error (e.g., RMSE, MAE) tends to increase for predictions further into the future (Day 2 to Day 7), which is detailed in the notebook's output.

### Prediction Visualization

![Prediction vs Actual](TTKOM.IS_first_day_prediction_last60days.png)
*(This plot shows the model's next-day prediction versus the actual closing price over the 60-day test period.)*

---

## How to Use

### Prerequisites
-   Python 3.8+
-   `pip` and `venv` (recommended)

### Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/your-username/StockPrice-LSTM-Forecaster.git
    cd StockPrice-LSTM-Forecaster
    ```

2.  **Create and activate a virtual environment:**
    ```bash
    python -m venv venv
    # On Windows:
    .\venv\Scripts\activate
    # On macOS/Linux:
    source venv/bin/activate
    ```

3.  **Install the required dependencies:**
    ```bash
    pip install tensorflow yfinance pandas numpy scikit-learn matplotlib
    ```

### Running the Model

1.  **Open the Jupyter Notebook:**
    Launch the `StockPrice_LSTM_Forecaster.ipynb` notebook.

2.  **Configure the Parameters (Optional):**
    You can easily change the target stock or model parameters in the first code cell:
    ```python
    # Change the stock symbol to forecast a different stock
    STOCK_SYMBOL = 'GOOGL'  # Example: Google

    # Adjust the sequence length or future prediction period
    SEQUENCE_LENGTH = 14
    FUTURE_PERIOD = 3
    ```

3.  **Run the Notebook:**
    Execute all the cells from top to bottom. The script will download the latest data, preprocess it, train the model, and generate the evaluation results and plots. The trained model file (`.keras`) and plot images (`.png`) will be saved in the project directory.