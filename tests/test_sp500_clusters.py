import contextlib
from datetime import date
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import networkx as nx
import pandas as pd

from sp500_clusters import (
    STATS_COLUMNS,
    cluster_tickers,
    download_prices,
    export_results,
    main,
    return_correlations,
)


class ClusterAnalysisTests(unittest.TestCase):
    def test_graph_excludes_self_loops_and_handles_all_solitary_tickers(self):
        correlations = pd.DataFrame(
            [[1.0, 0.8, -0.9], [0.8, 1.0, -0.8], [-0.9, -0.8, 1.0]],
            index=["AAA", "BBB", "CCC"],
            columns=["AAA", "BBB", "CCC"],
        )
        graph, clusters = cluster_tickers(correlations, threshold=0.7, seed=42)
        self.assertEqual(nx.number_of_selfloops(graph), 0)
        self.assertEqual(dict(graph.edges), {("AAA", "BBB"): {"weight": 0.8}})
        self.assertEqual(list(clusters.values()), [["AAA", "BBB"], ["CCC"]])

        _, clusters = cluster_tickers(correlations, threshold=0.8, seed=42)
        self.assertEqual(list(clusters.values()), [["AAA"], ["BBB"], ["CCC"]])

    def test_late_listing_does_not_gain_returns_before_first_price(self):
        prices = pd.DataFrame(
            {"AAA": [100, 102, None, 101, 104], "NEW": [None, None, 20, 21, 20]},
            index=pd.date_range("2024-01-02", periods=5),
        )
        correlations = return_correlations(prices, min_overlap=3)
        self.assertEqual(list(correlations.columns), ["AAA"])

    @patch("sp500_clusters.save_cluster_plot", side_effect=OSError("plot failed"))
    def test_failed_export_leaves_no_partial_result_directory(self, _save_plot):
        correlations = pd.DataFrame(
            [[1.0, 0.9], [0.9, 1.0]], index=["AAA", "BBB"], columns=["AAA", "BBB"]
        )
        graph, clusters = cluster_tickers(correlations, threshold=0.7, seed=42)
        with TemporaryDirectory() as temp:
            output = Path(temp)
            with self.assertRaisesRegex(OSError, "plot failed"):
                export_results(output, graph, clusters, correlations, threshold=0.7, seed=42)
            self.assertEqual(list(output.iterdir()), [])

    @patch("yfinance.download")
    def test_yahoo_adjusted_close_and_symbol_normalization(self, download):
        index = pd.date_range("2024-01-02", periods=2)
        columns = pd.MultiIndex.from_tuples([("Close", "BRK-B"), ("Open", "BRK-B")])
        download.return_value = pd.DataFrame([[10, 9], [11, 10]], index=index, columns=columns)
        result = download_prices(["brk.b", "7203.T"], date(2024, 1, 2), date(2024, 1, 4))
        self.assertEqual(download.call_args.args[0], ["7203.T", "BRK-B"])
        self.assertTrue(download.call_args.kwargs["auto_adjust"])
        self.assertEqual(result["BRK-B"].tolist(), [10, 11])
        self.assertTrue(result["7203.T"].isna().all())

    def test_offline_run_exports_plot_and_does_not_reuse_previous_outputs(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            prices = root / "prices.csv"
            prices.write_text(
                "Date,AAA,BBB\n2024-01-02,100,50\n2024-01-03,102,51\n"
                "2024-01-04,101,50.5\n2024-01-05,104,52\n",
                encoding="utf-8",
            )
            output = root / "results"
            args = ["--prices-csv", str(prices), "--min-overlap", "3", "--output-dir", str(output)]
            with contextlib.redirect_stdout(StringIO()):
                self.assertEqual(main(args), 0)
            first_run, = output.iterdir()
            stats_path = Path("Cluster Statistics", "Cluster_Statistics.csv")
            statistics = pd.read_csv(first_run / stats_path)
            self.assertEqual(statistics["Tickers"].tolist(), ["AAA, BBB"])
            image_path = first_run / statistics.loc[0, "Graph Path"]
            with image_path.open("rb") as image_file:
                self.assertEqual(image_file.read(2), b"\xff\xd8")

            with contextlib.redirect_stdout(StringIO()):
                self.assertEqual(main([*args, "--threshold", "1"]), 0)
            second_run, = set(output.iterdir()) - {first_run}
            statistics = pd.read_csv(second_run / stats_path)
            self.assertEqual(list(statistics.columns), STATS_COLUMNS)
            self.assertTrue(statistics.empty)
            solitary = second_run / "Solitary Tickers" / "Solitary_Tickers.txt"
            self.assertEqual(solitary.read_text(encoding="utf-8"), "AAA\nBBB\n")
            self.assertTrue(image_path.is_file())
