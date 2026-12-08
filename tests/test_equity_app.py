from datetime import date
from io import BytesIO
import unittest
from unittest.mock import patch

import pandas as pd


PRICES = (
    b"Date,AAA,BBB,GAP\n"
    b"2024-01-02,100,50,\n2024-01-03,102,51,\n2024-01-04,101,50.5,4\n"
    b"2024-01-05,104,52,\n2024-01-08,100,50,\n"
)


class EquityAppTests(unittest.TestCase):
    def setUp(self):
        from equity_app import create_app

        self.client = create_app().test_client()

    def test_landing_page_serves_a_clearly_labeled_demo(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"simulated prices", response.data)
        self.assertIn(b'"AAPL": "Apple"', response.data)
        self.assertIn(b"Company (ticker)", response.data)
        for asset in ("/static/app.css", "/static/app.js"):
            with self.client.get(asset) as response:
                self.assertEqual(response.status_code, 200)

    def test_csv_run_reports_coverage_and_includes_the_end_date(self):
        response = self.client.post(
            "/api/analyze",
            data={
                "source": "csv", "prices": (BytesIO(PRICES), "prices.csv"),
                "start": "2024-01-02", "end": "2024-01-05", "overlap": "3",
            },
        )
        self.assertEqual(response.status_code, 200, response.get_json())
        result = response.get_json()
        self.assertEqual(result["through"], "2024-01-05")
        self.assertEqual(result["requested_start"], "2024-01-02")
        self.assertEqual(result["requested_end"], "2024-01-05")
        self.assertEqual(result["sessions"], 4)
        self.assertEqual((result["analyzed"], result["requested"]), (2, 3))
        self.assertEqual(result["source"], "Uploaded CSV")
        self.assertEqual(result["excluded"], ["GAP"])
        self.assertEqual(result["clusters"][0]["strongest"]["tickers"], ["AAA", "BBB"])

    def test_invalid_file_and_reversed_dates_have_actionable_messages(self):
        response = self.client.post(
            "/api/analyze",
            data={"source": "csv", "prices": (BytesIO(b"Wrong,AAA\n2024-01-02,1\n"), "prices.csv")},
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("Date column", response.get_json()["error"])

        response = self.client.post(
            "/api/analyze", data={"source": "index", "start": "2024-02-01", "end": "2024-01-02"},
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("on or after the start", response.get_json()["error"])

    def test_watchlist_uses_exclusive_provider_end_date(self):
        prices = pd.DataFrame(
            {"AAA": [100, 104, 101, 105]}, index=pd.date_range("2024-01-02", periods=4)
        )
        with patch("equity_app.download_prices", return_value=prices) as download:
            response = self.client.post(
                "/api/analyze",
                data={
                    "source": "watchlist", "tickers": "aaa, AAA",
                    "start": "2024-01-02", "end": "2024-01-05", "overlap": "3",
                },
            )
        self.assertEqual(response.status_code, 200, response.get_json())
        self.assertEqual(response.get_json()["solitary"], ["AAA"])
        download.assert_called_once_with(["AAA"], date(2024, 1, 2), date(2024, 1, 6))

    def test_picker_and_full_index_use_same_constituent_directory(self):
        prices = pd.DataFrame(
            {"BRK-B": [100, 104, 101, 105], "AAPL": [50, 52, 50.5, 52.5]},
            index=pd.date_range("2024-01-02", periods=4),
        )
        directory = [("BRK.B", "Berkshire Hathaway"), ("AAPL", "Apple Inc.")]
        with (
            patch("equity_app.current_constituents", return_value=directory),
            patch("equity_app.download_prices", return_value=prices) as download,
        ):
            symbols = self.client.get("/api/constituents").get_json()
            self.assertEqual(symbols[0], {"ticker": "BRK.B", "company": "Berkshire Hathaway"})
            response = self.client.post(
                "/api/analyze",
                data={"source": "index", "start": "2024-01-02", "end": "2024-01-05", "overlap": "3"},
            )
        self.assertEqual(response.status_code, 200, response.get_json())
        download.assert_called_once_with(["BRK.B", "AAPL"], date(2024, 1, 2), date(2024, 1, 6))

    def test_automatic_overlap_adapts_to_a_short_selected_window(self):
        closes = [
            "2024-01-02,100,50", "2024-01-03,104,52", "2024-01-04,102,51",
            "2024-01-05,106,53", "2024-01-08,100,50", "2024-01-09,102,51",
            "2024-01-10,106,53", "2024-01-11,110,55", "2024-01-12,108,54",
        ]
        prices = ("Date,AAA,BBB\n" + "\n".join(closes)).encode()
        short = self.client.post(
            "/api/analyze",
            data={"source": "csv", "prices": (BytesIO(prices), "prices.csv"), "end": "2024-01-08"},
        )
        self.assertEqual(short.status_code, 400)
        self.assertIn("six trading dates", short.get_json()["error"])
        response = self.client.post(
            "/api/analyze",
            data={
                "source": "csv", "prices": (BytesIO(prices), "prices.csv"),
                "start": "2024-01-02", "end": "2024-01-11",
            },
        )
        self.assertEqual(response.status_code, 200, response.get_json())
        result = response.get_json()
        self.assertTrue(result["automatic_overlap"])
        self.assertEqual((result["sessions"], result["overlap"]), (8, 6))
        self.assertEqual(result["through"], "2024-01-11")
