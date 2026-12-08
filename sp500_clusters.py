"""Download adjusted prices and cluster tickers by daily return correlation."""

import argparse
from csv import reader
from datetime import date
from io import BytesIO
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TextIO
from urllib.request import Request, urlopen

import networkx as nx
import numpy as np
import pandas as pd


CONSTITUENTS_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
DEFAULT_START = date(2015, 1, 1)
DEFAULT_END = date(2023, 12, 31)
STATS_COLUMNS = [
    "Cluster ID",
    "Size",
    "Tickers",
    "Positively Correlated Clusters",
    "Negatively Correlated Clusters",
    "Neutral Clusters",
    "Graph Path",
]


def sp500_constituents() -> list[tuple[str, str]]:
    request = Request(
        CONSTITUENTS_URL,
        headers={"User-Agent": "SP500-Cluster-Analysis/0.1 (Python price analysis)"},
    )
    with urlopen(request, timeout=20) as response:
        tables = pd.read_html(BytesIO(response.read()), attrs={"id": "constituents"})
    return list(tables[0][["Symbol", "Security"]].itertuples(index=False, name=None))


def sp500_tickers() -> list[str]:
    return [ticker for ticker, _company in sp500_constituents()]


def download_prices(tickers: list[str], start: date, end: date) -> pd.DataFrame:
    import yfinance as yf

    normalized_symbols = set()
    for ticker in tickers:
        symbol = ticker.upper()
        # Yahoo uses a dash for these share classes and a dot for exchange suffixes.
        if symbol.endswith((".A", ".B", ".C")):
            symbol = f"{symbol[:-2]}-{symbol[-1]}"
        normalized_symbols.add(symbol)
    symbols = sorted(normalized_symbols)
    history = yf.download(
        symbols,
        start=start.isoformat(),
        end=end.isoformat(),
        auto_adjust=True,
        group_by="column",
        multi_level_index=True,
        progress=False,
    )
    if history is None or history.empty or "Close" not in history.columns:
        raise ValueError("Yahoo Finance returned no adjusted closing prices.")
    return history["Close"].reindex(columns=symbols)


def read_prices_csv(path: Path) -> pd.DataFrame:
    with path.open(encoding="utf-8-sig", newline="") as source:
        return parse_prices_csv(source)


def parse_prices_csv(source: TextIO) -> pd.DataFrame:
    header = next(reader(source), [])
    if "Date" not in header or len(header) < 2:
        raise ValueError("The prices CSV needs a Date column and at least one ticker column.")
    if len(set(header)) != len(header) or any(not name.strip() for name in header):
        raise ValueError("The prices CSV needs unique, nonempty column names.")
    source.seek(0)
    prices = pd.read_csv(source, dtype={"Date": str}, keep_default_na=False, na_values=[""])
    dates = pd.to_datetime(prices.pop("Date"), format="%Y-%m-%d", errors="raise")
    if dates.isna().any() or dates.duplicated().any():
        raise ValueError("Each prices CSV row must have a unique date.")
    prices.index = dates
    return prices.astype(float)


def return_correlations(prices: pd.DataFrame, min_overlap: int) -> pd.DataFrame:
    prices = prices.sort_index().sort_index(axis="columns")
    prices = prices.where(np.isfinite(prices) & (prices > 0)).dropna(how="all")
    prices = prices.interpolate(method="time", limit_area="inside")
    returns = prices.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    usable = (returns.count() >= min_overlap) & (returns.nunique() > 1)
    return returns.loc[:, usable].corr(min_periods=min_overlap)


def cluster_tickers(
    correlations: pd.DataFrame, threshold: float, seed: int
) -> tuple[nx.Graph, dict[int, list[str]]]:
    tickers = correlations.columns
    weights = correlations.to_numpy()
    rows, columns = np.where(np.triu(weights > threshold, k=1))
    graph = nx.Graph()
    graph.add_nodes_from(tickers)
    graph.add_weighted_edges_from(
        (tickers[row], tickers[column], float(weights[row, column]))
        for row, column in zip(rows, columns)
    )

    if graph.number_of_edges():
        communities = nx.community.louvain_communities(graph, seed=seed)
    else:
        communities = [{ticker} for ticker in graph]
    clusters = dict(enumerate(sorted(sorted(group) for group in communities)))
    return graph, clusters


def cluster_relationships(
    correlations: pd.DataFrame, clusters: dict[int, list[str]], threshold: float
) -> dict[int, dict[str, list[int]]]:
    relationships = {
        cluster_id: {"positive": [], "negative": [], "neutral": []}
        for cluster_id in clusters
    }
    for left, right in combinations(clusters, 2):
        pairwise = correlations.loc[clusters[left], clusters[right]].to_numpy()
        known = pairwise[np.isfinite(pairwise)]
        if not known.size:
            continue
        average = known.mean()
        if average > threshold:
            category = "positive"
        elif average < -threshold:
            category = "negative"
        else:
            category = "neutral"
        relationships[left][category].append(right)
        relationships[right][category].append(left)
    return relationships


def save_cluster_plot(graph: nx.Graph, cluster_id: int, seed: int, path: Path) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10, 10), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    positions = nx.spring_layout(graph, seed=seed)
    nx.draw_networkx_edges(graph, positions, ax=axes, alpha=0.45)
    nx.draw_networkx_nodes(graph, positions, ax=axes, node_color="#256388", node_size=500)
    nx.draw_networkx_labels(graph, positions, ax=axes, font_color="white", font_size=8)
    axes.set_title(f"Cluster {cluster_id} ({len(graph)} tickers)")
    axes.set_axis_off()
    figure.savefig(path, dpi=300)


def write_results(
    run_dir: Path,
    graph: nx.Graph,
    clusters: dict[int, list[str]],
    correlations: pd.DataFrame,
    threshold: float,
    seed: int,
) -> None:
    solitary_dir = run_dir / "Solitary Tickers"
    multi_dir = run_dir / "Cluster_Tickets"
    stats_dir = run_dir / "Cluster Statistics"
    for directory in (solitary_dir, multi_dir, stats_dir):
        directory.mkdir()

    solitary = sorted(nodes[0] for nodes in clusters.values() if len(nodes) == 1)
    (solitary_dir / "Solitary_Tickers.txt").write_text(
        "".join(f"{ticker}\n" for ticker in solitary), encoding="utf-8"
    )
    multi = {cluster_id: nodes for cluster_id, nodes in clusters.items() if len(nodes) > 1}
    relationships = cluster_relationships(correlations, multi, threshold)
    statistics = []
    for cluster_id, nodes in multi.items():
        members_path = multi_dir / f"Cluster_{cluster_id}_Tickers.txt"
        members_path.write_text("".join(f"{ticker}\n" for ticker in nodes), encoding="utf-8")
        graph_name = f"Cluster_{cluster_id}_Size_{len(nodes)}.jpeg"
        save_cluster_plot(graph.subgraph(nodes), cluster_id, seed, run_dir / graph_name)
        related = relationships[cluster_id]
        statistics.append(
            [
                cluster_id,
                len(nodes),
                ", ".join(nodes),
                ", ".join(map(str, related["positive"])),
                ", ".join(map(str, related["negative"])),
                ", ".join(map(str, related["neutral"])),
                graph_name,
            ]
        )
    pd.DataFrame(statistics, columns=STATS_COLUMNS).to_csv(
        stats_dir / "Cluster_Statistics.csv", index=False
    )


def export_results(
    output_dir: Path,
    graph: nx.Graph,
    clusters: dict[int, list[str]],
    correlations: pd.DataFrame,
    threshold: float,
    seed: int,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".staging-", dir=output_dir.resolve()) as temporary:
        staging_dir = Path(temporary)
        write_results(staging_dir, graph, clusters, correlations, threshold, seed)
        run_dir = staging_dir.with_name(staging_dir.name.replace(".staging-", "run-", 1))
        staging_dir.rename(run_dir)
    return run_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--prices-csv", type=Path, help="Read adjusted closing prices from a local CSV.")
    source.add_argument("--tickers", nargs="+", help="Download these symbols instead of the S&P 500 list.")
    parser.add_argument("--start", type=date.fromisoformat, help="First date to include (YYYY-MM-DD).")
    parser.add_argument("--end", type=date.fromisoformat, help="First date to exclude (YYYY-MM-DD).")
    parser.add_argument(
        "--threshold", type=float, default=0.7,
        help="Minimum correlation for an edge (default: 0.7, exclusive).",
    )
    parser.add_argument(
        "--min-overlap", type=int, default=30,
        help="Minimum shared daily returns per pair (default: 30).",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Seed for clustering and graph layout (default: 42).",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("Clusters"),
        help="Parent directory for run outputs (default: Clusters).",
    )
    args = parser.parse_args(argv)
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1.")
    if args.min_overlap < 2:
        parser.error("--min-overlap must be at least 2.")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 4294967295.")

    start, end = args.start, args.end
    if args.prices_csv is None:
        start = start or DEFAULT_START
        end = end or DEFAULT_END
    if start is not None and end is not None and start >= end:
        parser.error("--start must be earlier than --end.")

    try:
        if args.prices_csv is not None:
            prices = read_prices_csv(args.prices_csv)
            if start is not None:
                prices = prices.loc[prices.index >= pd.Timestamp(start)]
            if end is not None:
                prices = prices.loc[prices.index < pd.Timestamp(end)]
        else:
            prices = download_prices(args.tickers or sp500_tickers(), start, end)

        correlations = return_correlations(prices, args.min_overlap)
        if correlations.empty:
            raise ValueError(
                f"No tickers have at least {args.min_overlap} usable daily returns "
                "with enough variation to compute correlation."
            )
        graph, clusters = cluster_tickers(correlations, args.threshold, args.seed)
        run_dir = export_results(
            args.output_dir, graph, clusters, correlations, args.threshold, args.seed
        )
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")

    solitary_count = sum(len(group) == 1 for group in clusters.values())
    print(
        f"Analyzed {len(graph)} of {len(prices.columns)} tickers. "
        f"Found {len(clusters) - solitary_count} multi-ticker clusters "
        f"and {solitary_count} solitary tickers."
    )
    print(f"Results saved to {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
