"""Local browser workbench for the stock correlation analysis."""

import argparse
from datetime import date, timedelta
from functools import lru_cache
from io import StringIO
from math import ceil
import re
from threading import Lock

from flask import Flask, jsonify, render_template, request
import numpy as np
import pandas as pd

from sp500_clusters import (
    cluster_tickers,
    download_prices,
    parse_prices_csv,
    return_correlations,
    sp500_constituents,
)


DEFAULT_THRESHOLD = 0.7
DEFAULT_OVERLAP = 30
SHORTEST_AUTO_OVERLAP = 5
MAX_UPLOAD = 20 * 1024 * 1024
TICKER_PATTERN = re.compile(r"\^?[A-Z0-9][A-Z0-9.=-]{0,19}")
SOURCE_LABELS = {
    "index": "S&P 500 · Yahoo Finance",
    "watchlist": "Watchlist · Yahoo Finance",
    "csv": "Uploaded CSV",
}
DEMO_GROUPS = [
    ("AAPL", "AMD", "AVGO", "MSFT", "NVDA", "ORCL", "QCOM"),
    ("BAC", "C", "GS", "JPM", "WFC"),
    ("COP", "CVX", "SLB", "XOM"),
    ("ABBV", "JNJ", "MRK"),
]
DEMO_COMPANIES = {
    "AAPL": "Apple",
    "ABBV": "AbbVie",
    "AMD": "Advanced Micro Devices",
    "AVGO": "Broadcom",
    "BAC": "Bank of America",
    "C": "Citigroup",
    "CAT": "Caterpillar",
    "COP": "ConocoPhillips",
    "COST": "Costco Wholesale",
    "CVX": "Chevron",
    "DIS": "The Walt Disney Company",
    "GS": "Goldman Sachs",
    "JNJ": "Johnson & Johnson",
    "JPM": "JPMorgan Chase",
    "KO": "The Coca-Cola Company",
    "MRK": "Merck",
    "MSFT": "Microsoft",
    "NEE": "NextEra Energy",
    "NVDA": "Nvidia",
    "ORCL": "Oracle",
    "QCOM": "Qualcomm",
    "SLB": "SLB",
    "WFC": "Wells Fargo",
    "XOM": "Exxon Mobil",
}


def correlation_value(value: float) -> float | None:
    return round(float(value), 6) if np.isfinite(value) else None


def summarize(
    prices: pd.DataFrame,
    source: str,
    threshold: float,
    overlap: int | None,
    start: date | None = None,
    end: date | None = None,
) -> dict:
    prices = prices.where(np.isfinite(prices) & (prices > 0)).dropna(how="all")
    if prices.empty:
        raise ValueError("There are no usable prices in this date range. Check the dates or choose a wider range.")
    sessions = len(prices.index)
    automatic_overlap = overlap is None
    if automatic_overlap:
        if sessions <= SHORTEST_AUTO_OVERLAP:
            raise ValueError("Choose a range with at least six trading dates to compare five daily returns.")
        overlap = max(SHORTEST_AUTO_OVERLAP, min(DEFAULT_OVERLAP, ceil(0.8 * (sessions - 1))))
    correlations = return_correlations(prices, overlap)
    if correlations.empty:
        raise ValueError(
            f"No ticker has {overlap} usable daily returns with enough variation. "
            "Try a longer date range or a lower minimum number of shared returns under Advanced settings."
        )
    graph, partition = cluster_tickers(correlations, threshold, seed=42)
    groups = sorted(
        (members for members in partition.values() if len(members) > 1),
        key=lambda members: (-len(members), members),
    )
    clusters = []
    within_pairs = []
    for number, tickers in enumerate(groups, 1):
        values = correlations.loc[tickers, tickers].to_numpy(copy=True)
        left, right = np.triu_indices(len(tickers), k=1)
        pair_values = values[left, right]
        known = pair_values[np.isfinite(pair_values)]
        within_pairs.extend(known)
        strongest = int(np.nanargmax(pair_values))
        np.fill_diagonal(values, np.nan)
        members = [
            {"ticker": ticker, "correlation": correlation_value(np.nanmean(row))}
            for ticker, row in zip(tickers, values)
        ]
        clusters.append(
            {
                "id": number,
                "members": members,
                "correlation": correlation_value(known.mean()),
                "strongest": {
                    "tickers": [tickers[left[strongest]], tickers[right[strongest]]],
                    "correlation": correlation_value(pair_values[strongest]),
                },
                "links": list(graph.subgraph(tickers).edges) if len(tickers) <= 10 else [],
            }
        )
    return {
        "source": source,
        "requested_start": start.isoformat() if start else None,
        "requested_end": end.isoformat() if end else None,
        "from": prices.index.min().date().isoformat(),
        "through": prices.index.max().date().isoformat(),
        "sessions": sessions,
        "threshold": threshold,
        "overlap": overlap,
        "automatic_overlap": automatic_overlap,
        "analyzed": len(graph),
        "requested": len(prices.columns),
        "solitary": sorted(members[0] for members in partition.values() if len(members) == 1),
        "excluded": sorted(set(prices.columns) - set(graph)),
        "correlation": correlation_value(np.mean(within_pairs)) if within_pairs else None,
        "clusters": clusters,
    }


@lru_cache(maxsize=1)
def example() -> dict:
    sessions = pd.bdate_range("2024-01-02", "2024-12-31")
    rng = np.random.default_rng(37)
    market = rng.normal(0, 0.003, len(sessions))
    returns = {}
    for tickers, noise in zip(DEMO_GROUPS, (0.0045, 0.006, 0.007, 0.008)):
        factor = market + rng.normal(0, 0.014, len(sessions))
        for ticker in tickers:
            returns[ticker] = factor + rng.normal(0, noise, len(sessions))
    for ticker in ("CAT", "COST", "DIS", "KO", "NEE"):
        returns[ticker] = market + rng.normal(0, 0.014, len(sessions))
    prices = 100 * np.exp(pd.DataFrame(returns, index=sessions).cumsum())
    result = summarize(prices, "Demo · simulated prices", DEFAULT_THRESHOLD, DEFAULT_OVERLAP)
    return {**result, "companies": DEMO_COMPANIES}


@lru_cache(maxsize=1)
def current_constituents(_day: date) -> list[tuple[str, str]]:
    return sp500_constituents()


def form_date(value: str, label: str) -> date | None:
    if not value:
        return None
    try:
        result = date.fromisoformat(value)
    except ValueError:
        raise ValueError(f"Enter a valid {label} date.") from None
    if not date(1900, 1, 1) <= result <= date.today():
        raise ValueError(f"The {label} date must be between 1900 and today.")
    return result


def create_app() -> Flask:
    app = Flask(__name__)
    app.config.update(MAX_CONTENT_LENGTH=MAX_UPLOAD, TRUSTED_HOSTS=["localhost", "127.0.0.1"])
    yahoo_lock = Lock()

    @app.get("/")
    def index():
        today = date.today()
        end = today - timedelta(days=1)
        start = end.replace(year=end.year - 1, day=28) if end.month == 2 and end.day == 29 else end.replace(year=end.year - 1)
        return render_template(
            "index.html",
            start=start.isoformat(),
            end=end.isoformat(),
            today=today.isoformat(),
            example=example(),
            threshold=DEFAULT_THRESHOLD,
        )

    @app.get("/api/constituents")
    def constituents():
        try:
            stocks = current_constituents(date.today())
        except (OSError, ValueError, KeyError):
            return jsonify(error="The S&P 500 directory is unavailable. You can still enter ticker symbols below."), 502
        return jsonify([{"ticker": ticker, "company": company} for ticker, company in stocks])

    @app.errorhandler(413)
    def too_large(_error):
        return jsonify(error="The upload is too large. Use a CSV smaller than 20 MB."), 413

    @app.post("/api/analyze")
    def analyze():
        form = request.form
        source = form.get("source")
        if source not in SOURCE_LABELS:
            return jsonify(error="Choose a stock universe."), 400
        try:
            try:
                threshold = float(form.get("threshold", DEFAULT_THRESHOLD))
                minimum = form.get("overlap", "").strip()
                overlap = int(minimum) if minimum else None
            except ValueError:
                raise ValueError("Enter a correlation threshold and a whole number of shared returns.") from None
            if not 0 <= threshold <= 1 or (overlap is not None and overlap < 2):
                raise ValueError("The threshold must be 0 to 1, and the minimum shared returns must be at least 2.")
            start = form_date(form.get("start", ""), "start")
            end = form_date(form.get("end", ""), "end")
            if start and end and start > end:
                raise ValueError("Choose an end date on or after the start date.")
            if source == "csv":
                upload = request.files.get("prices")
                if not upload or not upload.filename:
                    raise ValueError("Choose a CSV file with adjusted closing prices.")
                try:
                    with StringIO(upload.read().decode("utf-8-sig"), newline="") as stream:
                        prices = parse_prices_csv(stream)
                except UnicodeError:
                    raise ValueError("Save the prices file as a UTF-8 CSV and upload it again.") from None
                except pd.errors.ParserError:
                    raise ValueError("The prices CSV contains a malformed row. Check that all rows have the same columns.") from None
                if len(prices.columns) > 1000:
                    raise ValueError("Use a CSV with at most 1,000 ticker columns.")
                if start:
                    prices = prices.loc[prices.index >= pd.Timestamp(start)]
                if end:
                    prices = prices.loc[prices.index <= pd.Timestamp(end)]
            else:
                if not start or not end:
                    raise ValueError("Choose both dates for a Yahoo Finance download.")
                if source == "watchlist":
                    tickers = sorted(set(re.split(r"[,\s]+", form.get("tickers", "").strip().upper())))
                    if not all(TICKER_PATTERN.fullmatch(ticker) for ticker in tickers) or len(tickers) > 1000:
                        raise ValueError("Enter up to 1,000 valid ticker symbols separated by commas or spaces.")
                else:
                    try:
                        tickers = [ticker for ticker, _company in current_constituents(date.today())]
                    except (OSError, ValueError, KeyError):
                        return jsonify(error="The S&P 500 list is unavailable. Try again or enter a watchlist instead."), 502
                try:
                    with yahoo_lock:
                        prices = download_prices(tickers, start, end + timedelta(days=1))
                except (OSError, ValueError):
                    return jsonify(error="Yahoo Finance returned no prices. Check the tickers and dates, or upload a CSV."), 502
            return jsonify(summarize(prices, SOURCE_LABELS[source], threshold, overlap, start, end))
        except ValueError as error:
            return jsonify(error=str(error)), 400

    return app


def main() -> None:
    from waitress import serve

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000, help="Local port (default: 8000).")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535.")
    print(f"Open http://127.0.0.1:{args.port} in your browser.", flush=True)
    serve(create_app(), host="127.0.0.1", port=args.port, max_request_body_size=MAX_UPLOAD)
