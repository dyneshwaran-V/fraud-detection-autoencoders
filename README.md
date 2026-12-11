### 🛡️ Fraud Detection Using Autoencoders

An unsupervised machine learning project that detects credit card fraud by training a Keras Autoencoder exclusively on normal transactions (`Class = 0`) and flagging unusual transactions whose reconstruction error exceeds a threshold.

### ⚙️ How It Works

1. 📂 **Data Loading & Cleaning:** Loads the [Kaggle Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (`284,807` rows, `31` columns) and removes `1,081` duplicate rows.
2. 🧹 **Preprocessing (No Data Leakage):** Splits the data into training and test sets (`80/20`, stratified), filters the training set to **normal transactions only** (`226,602` rows), and fits `StandardScaler` exclusively on normal training data before transforming the test set (`56,746` rows: `56,651` normal, `95` fraud).
3. 🧠 **Autoencoder Architecture:** A Keras `Sequential` network (`30 -> 16 -> 8 -> 16 -> 30`) with `relu` hidden layers, a `linear` output layer, Mean Squared Error (`mse`) loss, and the `adam` optimizer.
4. 🏋️ **Training:** Trained for `20` epochs (`batch_size=256`, `validation_split=0.1`) on normal transactions only. Fraud labels (`Class`) are never used during training.
5. 🚨 **Anomaly Detection:** Computes MSE reconstruction error on normal training transactions and sets the anomaly threshold to `mean + 3 * std` (`4.103441`). Test transactions with reconstruction error above this threshold are flagged as anomalies.

![Training and Validation Loss](model/loss_plot.png)

### 📊 Evaluation Results

Evaluated on the held-out test set (`56,746` transactions, `95` actual fraud cases):

| Metric | Value |
| :--- | :--- |
| **Threshold (MSE)** | `4.103441` |
| **Flagged Transactions** | `326` |
| **Detected Fraud** | `70 / 95` |
| **Precision** | `0.2147` |
| **Recall** | `0.7368` |
| **F1-Score** | `0.3325` |

**Confusion Matrix** (`rows = Actual [0, 1]`, `cols = Predicted [0, 1]`):

```text
[[56395   256]
 [   25    70]]
```

### ⚖️ Threshold Selection & Trade-offs

- 🎯 **Threshold Selection:** The threshold (`mean + 3 * std` of normal training reconstruction errors) is chosen without looking at test fraud labels.
- 🔄 **Precision vs. Recall Trade-off:** Lowering the threshold catches more fraud (higher Recall) at the cost of more false alarms (lower Precision). Raising the threshold reduces false alarms (higher Precision) but risks missing subtle fraud cases (lower Recall).

### 📁 Project Structure

```text
fraud-detection-autoencoder/
├── dataset/
│   └── creditcard.csv
├── model/
│   ├── autoencoder.keras
│   ├── loss_plot.png
│   ├── metrics.json
│   └── test_results.csv
├── app.py
├── train.py
├── requirements.txt
└── README.md
```

### 🚀 Setup & Execution

1. **Create a virtual environment and install dependencies:**
   ```powershell
   uv venv
   uv pip install -r requirements.txt
   ```
   *(Or using standard `pip`: `pip install -r requirements.txt`)*

2. 📥 **Download the dataset (not included in repo):**
   `dataset/creditcard.csv` (~150 MB) is excluded via `.gitignore` due to GitHub's 100 MB file size limit. Download it from the [Kaggle Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it at `dataset/creditcard.csv`.

3. **Train and evaluate the model:**
   ```powershell
   .venv\Scripts\python.exe train.py
   ```

4. **Launch the Streamlit dashboard:**
   ```powershell
   .venv\Scripts\streamlit.exe run app.py
   ```
   Open `http://localhost:8501` in your browser to view the Executive Summary, KPI cards, Unusualness Score distribution, Alert Outcome Breakdown, and filterable Flagged Transactions table.
