import os
import re
from pathlib import Path
from typing import Optional

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

try:
    from groq import Groq
except ImportError:  # App can still run in local statistics-only mode.
    Groq = None

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "stock_prices.csv"
PROMPT_PATH = BASE_DIR / "prompts" / "trend_prompt.txt"
REQUIRED_COLUMNS = ["date", "symbol", "open", "high", "low", "close", "volume"]
ADVICE_PATTERN = re.compile(r"\b(buy|sell|hold|target|will\s+rise)\b", re.I)

st.set_page_config(page_title="Stock Price Trend Narrator", page_icon="📈", layout="wide")
load_dotenv(BASE_DIR / ".env")


def validate_data(raw: pd.DataFrame, enforce_minimum: bool = False) -> pd.DataFrame:
    if raw is None or raw.empty:
        raise ValueError("The CSV is empty. Please provide rows of daily stock data.")
    df = raw.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    df = df[REQUIRED_COLUMNS].copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    if df["date"].isna().any():
        raise ValueError("Invalid date found. Use dates such as YYYY-MM-DD.")
    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
    if (df["symbol"] == "").any() or df["symbol"].isin(["NAN", "NONE"]).any():
        raise ValueError("Every row must have a stock symbol.")
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if df[["open", "high", "low", "close", "volume"]].isna().any().any():
        raise ValueError("Open, high, low, close and volume must contain valid numbers.")
    if (df[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("Stock prices must be greater than zero.")
    if (df["volume"] < 0).any():
        raise ValueError("Volume cannot be negative.")
    if (df["high"] < df[["open", "close", "low"]].max(axis=1)).any():
        raise ValueError("High must be at least as large as open, close and low.")
    if (df["low"] > df[["open", "close", "high"]].min(axis=1)).any():
        raise ValueError("Low must be no greater than open, close and high.")
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    if df.duplicated(["symbol", "date"]).any():
        raise ValueError("Duplicate date-and-symbol rows exist in this file.")
    if enforce_minimum and len(df) < 250:
        raise ValueError(f"The assignment dataset needs at least 250 rows; this file has {len(df)}.")
    return df


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    result = df.sort_values(["symbol", "date"]).copy()
    grouped = result.groupby("symbol", group_keys=False)
    result["daily_return_pct"] = grouped["close"].pct_change() * 100
    result["moving_average_20"] = grouped["close"].transform(
        lambda s: s.rolling(20, min_periods=1).mean()
    )
    result["volatility_20_pct"] = grouped["daily_return_pct"].transform(
        lambda s: s.rolling(20, min_periods=2).std()
    )
    return result.reset_index(drop=True)


def period_stats(frame: pd.DataFrame) -> dict:
    f = frame.sort_values("date")
    if f.empty:
        return {}
    first, last = float(f.iloc[0].close), float(f.iloc[-1].close)
    returns = f.dropna(subset=["daily_return_pct"])
    up = returns.loc[returns["daily_return_pct"].idxmax()] if not returns.empty else None
    down = returns.loc[returns["daily_return_pct"].idxmin()] if not returns.empty else None
    vol = f["volatility_20_pct"].dropna()
    return {
        "symbol": str(f.iloc[0].symbol), "start_date": f.date.min().strftime("%Y-%m-%d"),
        "end_date": f.date.max().strftime("%Y-%m-%d"), "trading_days": int(len(f)),
        "first_close": round(first, 2), "last_close": round(last, 2),
        "period_change_pct": round((last-first)/first*100, 2),
        "average_close": round(float(f.close.mean()), 2),
        "highest_price": round(float(f.high.max()), 2), "lowest_price": round(float(f.low.min()), 2),
        "average_volume": int(round(float(f.volume.mean()))),
        "latest_ma20": round(float(f.iloc[-1].moving_average_20), 2),
        "average_volatility_20_pct": round(float(vol.mean()), 2) if not vol.empty else None,
        "biggest_daily_gain_pct": round(float(up.daily_return_pct), 2) if up is not None else None,
        "biggest_daily_gain_date": up.date.strftime("%Y-%m-%d") if up is not None else None,
        "biggest_daily_drop_pct": round(float(down.daily_return_pct), 2) if down is not None else None,
        "biggest_daily_drop_date": down.date.strftime("%Y-%m-%d") if down is not None else None,
    }


def groq_client():
    key = None
    try:
        key = st.secrets.get("GROQ_API_KEY")
    except Exception:
        pass
    key = key or os.getenv("GROQ_API_KEY")
    if not key or Groq is None:
        return None
    return Groq(api_key=key)


def make_explanation(stats_list: list[dict], question: str = "", comparison: bool = False) -> tuple[str, str]:
    """Return explanation and source label. Numeric facts are computed before the LLM call."""
    client = groq_client()
    if client is None:
        lines = []
        for s in stats_list:
            vol = "not available" if s["average_volatility_20_pct"] is None else f"{s['average_volatility_20_pct']}%"
            lines.append(
                f"**{s['symbol']}** covers {s['trading_days']} trading days ({s['start_date']} to {s['end_date']}). "
                f"Its closing price changed from {s['first_close']} to {s['last_close']} "
                f"({s['period_change_pct']:+.2f}% over this selected period). The average closing price was "
                f"{s['average_close']}, the highest high was {s['highest_price']}, and the lowest low was "
                f"{s['lowest_price']}. Average 20-day volatility: {vol}."
            )
        note = " ".join(lines)
        if question:
            note += " The available dataset was checked for the stock symbol(s) identified in your question."
        return note + "\n\n*This is a calculation-based explanation. Add a Groq API key to enable AI-generated wording.*", "Pandas fallback"

    system = PROMPT_PATH.read_text(encoding="utf-8") if PROMPT_PATH.exists() else (
        "Explain only the supplied historical statistics. Never give investment advice or predict prices. "
        "Do not invent figures. If data is insufficient, say so."
    )
    payload = {"user_question": question, "historical_statistics_calculated_by_pandas": stats_list,
               "comparison": comparison}
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "system", "content": system}, {"role": "user", "content": str(payload)}],
        temperature=0.2, max_tokens=650,
    )
    answer = (response.choices[0].message.content or "").strip()
    if not answer:
        raise ValueError("The AI returned an empty explanation.")
    if ADVICE_PATTERN.search(answer):
        raise ValueError("AI output was rejected by the no-investment-advice safety check. Please rephrase the question.")
    return answer, "Groq AI"


def find_symbols(question: str, symbols: list[str]) -> list[str]:
    upper = question.upper()
    found = [s for s in symbols if re.search(rf"(?<![A-Z0-9]){re.escape(s)}(?![A-Z0-9])", upper)]
    return found


def sample_csv_download(df: pd.DataFrame, symbols: list[str]) -> bytes:
    return df[df.symbol.isin(symbols)][REQUIRED_COLUMNS].to_csv(index=False).encode("utf-8")

# -------------------- Load built-in dataset --------------------
st.title("📈 Stock Price Trend Narrator")
st.caption("Explore historical stock movements with pandas calculations and plain-language explanations.")
st.info("For learning only, not investment advice. This app describes historical data; it does not recommend actions or predict future prices.")

if not DATA_PATH.exists():
    st.error("Built-in dataset not found. Expected file: data/stock_prices.csv")
    st.stop()
try:
    built_in = validate_data(pd.read_csv(DATA_PATH), enforce_minimum=True)
except Exception as exc:
    st.error(f"Could not load built-in dataset: {exc}")
    st.stop()

# Uploaded rows are optional and are merged in-memory for this Streamlit session.
upload = st.file_uploader("Add or update stock data (optional CSV)", type=["csv"], help="Built-in historical data loads automatically. Uploading is optional.")
combined = built_in.copy()
if upload is not None:
    try:
        extra = validate_data(pd.read_csv(upload))
        combined = pd.concat([built_in, extra], ignore_index=True)
        # Uploaded rows take precedence for a matching symbol/date.
        combined = combined.drop_duplicates(["symbol", "date"], keep="last")
        st.success(f"Added {len(extra)} valid uploaded row(s). Matching dates were updated from the uploaded file.")
    except Exception as exc:
        st.error(f"Upload not applied: {exc}")
        st.stop()

stock_data = add_indicators(combined)
symbols = sorted(stock_data.symbol.unique().tolist())
st.caption(f"Dataset ready: {len(stock_data):,} rows · {len(symbols)} symbols · {stock_data.date.min().date()} to {stock_data.date.max().date()}")

with st.expander("Preview available historical data", expanded=False):
    st.dataframe(stock_data[REQUIRED_COLUMNS].head(30), use_container_width=True, hide_index=True)
    st.download_button("Download combined dataset", data=stock_data[REQUIRED_COLUMNS].to_csv(index=False).encode("utf-8"),
                       file_name="combined_stock_prices.csv", mime="text/csv")

st.subheader("Explore a stock")
selected = st.selectbox("Select stock symbol", symbols)
selected_frame = stock_data[stock_data.symbol == selected].copy()
min_d, max_d = selected_frame.date.min().date(), selected_frame.date.max().date()
date_range = st.date_input("Historical date range", value=(min_d, max_d), min_value=min_d, max_value=max_d)
if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
    start_d, end_d = date_range
else:
    start_d = end_d = date_range
filtered = selected_frame[(selected_frame.date.dt.date >= start_d) & (selected_frame.date.dt.date <= end_d)]
if filtered.empty:
    st.warning("No trading records exist in this date range. Choose another range.")
    st.stop()
stats = period_stats(filtered)

c1, c2, c3, c4 = st.columns(4)
c1.metric("First close", f"{stats['first_close']:,.2f}")
c2.metric("Latest close", f"{stats['last_close']:,.2f}")
c3.metric("Period change", f"{stats['period_change_pct']:+.2f}%")
c4.metric("20-day volatility", "N/A" if stats["average_volatility_20_pct"] is None else f"{stats['average_volatility_20_pct']:.2f}%")
chart = filtered[["date", "close", "moving_average_20"]].melt(id_vars="date", var_name="series", value_name="price")
fig = px.line(chart, x="date", y="price", color="series", title=f"{selected}: closing price and 20-day moving average")
st.plotly_chart(fig, use_container_width=True)
st.dataframe(pd.DataFrame([{"Metric": k.replace("_", " ").title(), "Value": v if v is not None else "N/A"} for k, v in stats.items()]),
             use_container_width=True, hide_index=True)

st.subheader("Ask a question about any available stock")
st.write("Examples: Explain TCS historical performance · Compare DEMO_A and DEMO_B · What was the highest price of INFY?")
question = st.text_input("Your stock question", placeholder="e.g. Explain the historical performance of DEMO_A")
if st.button("Ask Stock Narrator", type="primary", disabled=not question.strip()):
    matched = find_symbols(question, symbols)
    if not matched:
        st.warning("I could not identify a stock symbol in your question. Use one of these available symbols: " + ", ".join(symbols))
    else:
        # Use the selected date window consistently for every symbol in a query.
        q_frames = [stock_data[(stock_data.symbol == sym) & (stock_data.date.dt.date >= start_d) & (stock_data.date.dt.date <= end_d)] for sym in matched]
        q_stats = [period_stats(frame) for frame in q_frames if not frame.empty]
        if not q_stats:
            st.warning("No records for the requested stock symbol(s) in the selected date range.")
        else:
            try:
                with st.spinner("Checking historical data and preparing explanation..."):
                    answer, source = make_explanation(q_stats, question=question, comparison=len(q_stats) > 1)
                st.session_state["query_answer"] = answer
                st.session_state["query_source"] = source
            except Exception as exc:
                st.session_state.pop("query_answer", None)
                st.error(str(exc))
if st.session_state.get("query_answer"):
    st.markdown("### Narrator response")
    st.caption("Explanation source: " + st.session_state.get("query_source", "Pandas"))
    st.markdown(st.session_state["query_answer"])

st.subheader("Compare two stocks")
if len(symbols) >= 2:
    left, right = st.columns(2)
    with left:
        sym_a = st.selectbox("First stock", symbols, index=0, key="compare_first")
    with right:
        sym_b = st.selectbox("Second stock", symbols, index=1, key="compare_second")
    if sym_a == sym_b:
        st.warning("Choose two different symbols.")
    else:
        frames, comp_stats = [], []
        for sym in [sym_a, sym_b]:
            f = stock_data[(stock_data.symbol == sym) & (stock_data.date.dt.date >= start_d) & (stock_data.date.dt.date <= end_d)]
            if not f.empty:
                frames.append(f)
                comp_stats.append(period_stats(f))
        if len(comp_stats) == 2:
            compare_fig = px.line(pd.concat(frames), x="date", y="close", color="symbol", title="Historical closing-price comparison")
            st.plotly_chart(compare_fig, use_container_width=True)
            st.dataframe(pd.DataFrame(comp_stats), use_container_width=True, hide_index=True)
            if st.button("Explain this comparison"):
                try:
                    answer, source = make_explanation(comp_stats, question=f"Compare {sym_a} and {sym_b} over the selected period.", comparison=True)
                    st.session_state["compare_answer"] = answer
                    st.session_state["compare_source"] = source
                except Exception as exc:
                    st.error(str(exc))
            if st.session_state.get("compare_answer"):
                st.caption("Explanation source: " + st.session_state.get("compare_source", "Pandas"))
                st.markdown(st.session_state["compare_answer"])
        else:
            st.info("Both stocks need records in the selected date range to compare them.")
else:
    st.info("Upload a dataset containing at least two symbols to enable comparison.")

with st.expander("What do the indicators mean?"):
    st.markdown("- **Daily return:** percentage change in closing price from the previous trading day.\n- **20-day moving average:** average close over the latest 20 trading days.\n- **Volatility:** standard deviation of daily returns over a rolling 20-day window; it describes historical variation, not direction.")

sample_symbols = sorted(built_in.symbol.unique().tolist())
st.download_button("Download built-in sample CSV", data=sample_csv_download(built_in, sample_symbols),
                   file_name="stock_prices_sample.csv", mime="text/csv")
st.caption("All statistics are calculated with pandas. Groq receives compact calculated summaries, not the full CSV. Historical analysis only; no investment recommendations or future-price predictions.")
