# S&P 500 Cluster Analysis

Find groups of stocks whose daily returns move together. The tool builds a weighted correlation graph, detects communities with Louvain, and exports ticker lists, cluster statistics, and JPEG network plots.

## Analyst app

Install the browser app in a Python 3.10 or later virtual environment.

```bash
python -m pip install .
equity-clusters
```

Open [127.0.0.1:8000](http://127.0.0.1:8000). The app starts with a labeled demo that uses simulated prices and works offline. Pick a start and end date, or choose **1M**, **3M**, **6M**, **1Y**, or **YTD** to set the start relative to the selected end date. Both dates are inclusive.

Use **Pick stocks** to search the current S&P 500 by company or symbol, or paste a list of tickers. Choose **All S&P 500** to run the whole index. You can also upload a **CSV** of adjusted closing prices and leave the dates blank to use the full file.

The result shows the requested interval and the trading dates available in that interval. The app adjusts the minimum shared returns for short windows, with a default floor of five. You can set an explicit minimum under **Advanced settings**.

Select a cluster to see its members and strongest pair. **Download CSV** exports all tickers, including unclustered and excluded ones, along with the requested interval, available price dates, and analysis settings. CSV uploads are processed locally. The stock directory and Yahoo Finance downloads require internet access.

## Set up a Python environment

Requires Python 3.10 or later. From the repository root, create a virtual environment and install the project.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
```

In Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`. You can also install with `python -m pip install -r requirements.txt` and run `python Analysis.py` from the checkout.

## Run

With no arguments, the tool looks up the current S&P 500 constituent list on Wikipedia and downloads adjusted closing prices from Yahoo Finance for the original date window, from January 1, 2015 up to December 31, 2023, exclusive. Because the list reflects current membership, the default run is subject to survivorship bias.

```bash
sp500-clusters
sp500-clusters --tickers AAPL MSFT JPM --start 2024-01-01 --end 2025-01-01
sp500-clusters --help
```

`--start` is inclusive and `--end` is exclusive. To analyze a historical universe, supply its symbols through `--tickers` or use your own price CSV.

### Run offline

Provide a UTF-8 CSV with a `Date` column in `YYYY-MM-DD` format and one column per ticker. Use adjusted closing prices, one row per trading date, and empty cells for missing prices. The tool uses the full file unless you pass start or end dates.

```csv
Date,AAA,BBB
2024-01-02,100,50
2024-01-03,102,51
2024-01-04,101,50.5
2024-01-05,104,52
```

Save the example as `prices.csv` and lower the minimum overlap for this short fixture.

```bash
sp500-clusters --prices-csv prices.csv --min-overlap 3 --output-dir Clusters
```

### Method and results

The tool interpolates missing prices between observed prices and computes daily percentage returns. It drops tickers with too few usable returns or no return variation. Pearson correlations require 30 overlapping returns by default. Change this with `--min-overlap`.

Two distinct tickers share an edge when their correlation exceeds `--threshold` (default `0.7`). The correlation is the edge weight. Louvain clustering and plot layouts use `--seed` (default `42`). Results can differ from the original script because the graph excludes self-loops and interpolation leaves leading and trailing gaps empty.

Each run prints its results directory inside `Clusters/` or the parent supplied with `--output-dir`. It contains:

- `Solitary Tickers/Solitary_Tickers.txt` for single-member communities.
- `Cluster_Tickets/Cluster_<id>_Tickers.txt` and `Cluster_<id>_Size_<n>.jpeg` for multi-ticker communities.
- `Cluster Statistics/Cluster_Statistics.csv` with ticker membership, cross-cluster relationships, and plot filenames relative to the run directory. Relationships use the mean of available pairwise correlations. A pair with no available correlations is left out.

Run the offline regression tests with `python -m unittest discover -s tests`.
