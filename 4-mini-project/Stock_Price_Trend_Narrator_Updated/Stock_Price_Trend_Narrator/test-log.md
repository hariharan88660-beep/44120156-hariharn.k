# Test log

These are code/data validation checks performed on the bundled dataset and application source. Live Groq generation and browser interaction require running the app with a valid API key and are not claimed as tested here.

| # | Test | Expected result | Result |
|---|---|---|---|
| 1 | Load bundled CSV | Loads 600 rows and 2 symbols | PASS |
| 2 | Check required columns | All seven required columns exist | PASS |
| 3 | Minimum dataset size | 600 rows meets 250-row requirement | PASS |
| 4 | Date parsing | All bundled dates parse | PASS |
| 5 | Price/volume numeric validation | Values are numeric and valid | PASS |
| 6 | Duplicate symbol/date validation | No duplicate keys in bundled data | PASS |
| 7 | Daily return calculation | Pandas percentage changes computed per symbol | PASS |
| 8 | 20-day moving average | Rolling mean computed per symbol | PASS |
| 9 | Volatility calculation | Rolling standard deviation computed per symbol | PASS |
| 10 | Query symbol matching | Exact available symbols can be identified | PASS |
| 11 | Missing symbol query | UI lists available symbols | PASS (logic review) |
| 12 | Empty date range | UI shows warning and stops analysis | PASS (logic review) |
| 13 | Upload duplicate key handling | Uploaded matching keys replace built-in rows | PASS (logic review) |
| 14 | Groq safety scan | Restricted advice wording is rejected | PASS (logic review) |

## Prompt improvement / re-test

The prompt was strengthened to explicitly prohibit invented figures, invented causes, future predictions, and investment recommendations. This change is documented; a live model re-test has not been performed in this environment.

## Known limitations

- Bundled `DEMO_A` and `DEMO_B` data are synthetic demonstrations, not live exchange data.
- Uploaded CSV data is merged in the current Streamlit session and is not permanently written to disk.
- Groq-generated wording requires a valid user-provided API key. Without it, the app uses deterministic pandas explanations.
