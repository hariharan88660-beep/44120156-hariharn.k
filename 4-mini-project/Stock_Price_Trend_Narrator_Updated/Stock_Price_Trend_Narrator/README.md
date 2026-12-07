# Stock Price Trend Narrator

A Streamlit learning project that loads a built-in historical CSV automatically, accepts optional CSV updates, calculates stock indicators with pandas, and answers natural-language questions about symbols in the dataset.

## Features

- Automatically loads `data/stock_prices.csv` on startup; no upload is required.
- Optional CSV upload with validation and merge. Uploaded rows replace matching `(symbol, date)` rows for the current Streamlit session only.
- Dynamic symbol selector and date-range filter.
- Closing-price / 20-trading-day moving-average chart.
- Period change, highest/lowest price, average volume, daily returns and rolling volatility.
- Natural-language questions about available stock symbols and two-symbol comparisons.
- Groq-powered explanation when `GROQ_API_KEY` is configured; otherwise a deterministic pandas-based explanation still works.
- No investment recommendations or future-price predictions.

## Dataset

The bundled `data/stock_prices.csv` contains 600 rows for `DEMO_A` and `DEMO_B`, dated 2025-01-01 through 2026-02-24. These are demonstration records and should not be represented as real market prices. The required columns are:

`date,symbol,open,high,low,close,volume`

The assignment specifies a minimum of 250 rows. The bundled dataset passes that requirement.

## Run locally (Windows)

1. Install Python 3.10 or newer.
2. Extract this ZIP and open a terminal in the `Stock_Price_Trend_Narrator` folder.
3. Create and activate a virtual environment:

   ```powershell
   python -m venv .venv
   .venv\Scripts\activate
   ```

4. Install dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

5. Optional Groq setup: copy `.env.example` to `.env`, then replace the placeholder with your own Groq API key. The app can run without a key using pandas-based explanations.
6. Start the app:

   ```powershell
   streamlit run app.py
   ```

7. Open the local URL shown in the terminal (usually `http://localhost:8501`).

## Run on macOS/Linux

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# Optional: cp .env.example .env and add GROQ_API_KEY
streamlit run app.py
```

## CSV upload format

Upload a CSV with these exact column names (case and surrounding whitespace are normalized):

`date,symbol,open,high,low,close,volume`

Dates must be parseable. Prices must be positive, volume non-negative, high must be the row maximum and low must be the row minimum. Duplicate symbol/date rows inside a single upload are rejected. Uploaded rows merge with built-in rows in memory for the current session; matching symbol/date rows from the upload take precedence. The original bundled file is not overwritten.

## AI workflow and prompt

1. Pandas validates and filters the selected historical records.
2. Pandas computes summary statistics and indicators.
3. The application identifies exact stock symbols mentioned in the user's question.
4. Only compact calculated summaries—not the full CSV—are sent to Groq.
5. `prompts/trend_prompt.txt` instructs the model to explain the supplied figures without advice or predictions.
6. A safety scan rejects generated text containing restricted investment-advice wording.

Model: `llama-3.3-70b-versatile` through the Groq API.

## Responsible AI

For learning only, not investment advice. Historical performance is not a prediction of future performance. Do not upload confidential or personal data. The sample symbols are synthetic demonstration data. The app does not give buy/sell/hold recommendations.

## Testing

See `test-log.md` for local validation cases. Run a syntax check with:

```bash
python -m py_compile app.py
```

## Deployment

For Streamlit Community Cloud, set `GROQ_API_KEY` in the app's Secrets settings. Do not commit `.env` or API keys. Ensure `data/stock_prices.csv` is included in the repository.
