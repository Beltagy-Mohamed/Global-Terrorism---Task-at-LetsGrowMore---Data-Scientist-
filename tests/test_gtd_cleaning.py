"""Synthetic GTD regressions; execute only the reviewed transformation cells."""

import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd


def run_cells(frame, numbers):
    notebook = json.loads(Path("Global_Terrorism_pynb.ipynb").read_text(encoding="utf-8"))
    namespace = {"df": frame.copy(), "pd": pd, "np": np,
                 "get_missing_values": lambda frame: frame.isna().sum()}
    for number in numbers:
        source = "".join(notebook["cells"][number - 1]["source"])
        exec(source, namespace)
    return namespace


class GeographyTests(unittest.TestCase):
    def test_dml04_country_key_lookup_fills_only_missing_coordinate(self):
        frame = pd.DataFrame({"country_txt": ["A", "A", "A"],
                              "longitude": [10.0, 20.0, np.nan],
                              "latitude": [30.0, 40.0, 39.0]})
        result = run_cells(frame, [14, 15])["df"]
        self.assertEqual(result.loc[2, "longitude"], 15.0)
        self.assertEqual(result.loc[2, "latitude"], 39.0)

    def test_dml04_unknown_coordinates_do_not_remove_incidents(self):
        frame = pd.DataFrame({"country_txt": ["A", "B"],
                              "longitude": [10.0, np.nan], "latitude": [30.0, np.nan]})
        result = run_cells(frame, [14, 15, 16, 17])
        self.assertEqual(len(result["df"]), 2)

    def test_dml04_out_of_range_coordinate_does_not_remove_incident(self):
        frame = pd.DataFrame({"country_txt": ["A"], "longitude": [200.0], "latitude": [40.0]})
        result = run_cells(frame, [13])["df"]
        self.assertEqual(len(result), 1)


class CasualtyTests(unittest.TestCase):
    def test_dml05_unknown_killed_count_is_not_zero(self):
        frame = pd.DataFrame({"nkill": [np.nan, 0.0, 2.0], "nwound": [0.0, 0.0, 1.0]})
        result = run_cells(frame, [12])["df"]
        self.assertTrue(pd.isna(result.loc[0, "nkill"]))

    def test_dml05_unknown_presence_has_its_own_category(self):
        frame = pd.DataFrame({"killed_number": [np.nan, 0.0, 2.0],
                              "wounded_number": [0.0, 0.0, np.nan]})
        result = run_cells(frame, [25])["df"]
        self.assertEqual(result["killed_ny"].tolist(), ["Unknown", "No", "Yes"])


class GeographyContractTests(unittest.TestCase):
    def test_rerunning_geography_preserves_raw_values_and_estimate_labels(self):
        from gtd_cleaning import prepare_geography
        frame = pd.DataFrame({"country_txt": ["A", "A"],
                              "longitude": [10.0, np.nan], "latitude": [20.0, 25.0]})
        once = prepare_geography(frame)

        twice = prepare_geography(once)

        pd.testing.assert_frame_equal(twice, once)

    def test_non_range_index_raw_values_and_imputation_flags_are_preserved(self):
        from gtd_cleaning import prepare_geography
        frame = pd.DataFrame({"country_txt": ["A", "A", "B"],
                              "longitude": [10.0, np.nan, np.nan],
                              "latitude": [20.0, 25.0, np.nan]}, index=[7, 11, 42])
        original = frame.copy(deep=True)

        result = prepare_geography(frame)

        pd.testing.assert_frame_equal(frame, original)
        self.assertEqual(result.index.tolist(), [7, 11, 42])
        self.assertTrue(pd.isna(result.loc[11, "longitude_raw"]))
        self.assertEqual(result.loc[11, "latitude"], 25.0)
        self.assertEqual(result["coordinate_status"].tolist(),
                         ["Observed", "Country-mean estimate", "Unknown"])
        self.assertEqual(result["longitude_imputed"].tolist(), [False, True, False])
        self.assertEqual(result["latitude_imputed"].tolist(), [False, False, False])

    def test_invalid_coordinates_are_not_donors_and_bounds_are_inclusive(self):
        from gtd_cleaning import prepare_geography
        frame = pd.DataFrame({"country_txt": ["A", "A"],
                              "longitude": [180.0, 181.0], "latitude": [-90.0, "bad"]})
        result = prepare_geography(frame)
        self.assertEqual(result["longitude"].tolist(), [180.0, 180.0])
        self.assertEqual(result["latitude"].tolist(), [-90.0, -90.0])
        self.assertEqual(result["longitude_invalid"].tolist(), [False, True])
        self.assertEqual(result["latitude_invalid"].tolist(), [False, True])

    def test_unknown_country_names_are_not_shared_imputation_groups(self):
        from gtd_cleaning import prepare_geography
        for country in ("Unknown", " unknown ", "", None):
            with self.subTest(country=country):
                frame = pd.DataFrame({"country_txt": [country, country],
                                      "longitude": [10.0, np.nan], "latitude": [20.0, np.nan]})
                result = prepare_geography(frame)
                self.assertTrue(pd.isna(result.loc[1, "longitude"]))
                self.assertEqual(result.loc[1, "coordinate_status"], "Unknown")

    def test_missing_geography_schema_is_explicit(self):
        from gtd_cleaning import prepare_geography
        with self.assertRaisesRegex(ValueError, "latitude"):
            prepare_geography(pd.DataFrame({"country_txt": [], "longitude": []}))

    def test_duplicate_geography_columns_are_rejected(self):
        from gtd_cleaning import prepare_geography
        frame = pd.DataFrame([["A", 1, 2, 3]],
                             columns=["country_txt", "longitude", "latitude", "latitude"])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            prepare_geography(frame)


class CasualtyContractTests(unittest.TestCase):
    def test_partial_counts_give_lower_bound_not_invented_total(self):
        from gtd_cleaning import add_casualty_fields
        frame = pd.DataFrame({"killed_number": [np.nan, 0, 2, np.nan, 0],
                              "wounded_number": [np.nan, 0, np.nan, 4, np.nan]})
        result = add_casualty_fields(frame)
        self.assertEqual(result["total_victims"].tolist(), ["Unknown", "No", "Yes", "Yes", "Unknown"])
        self.assertTrue(pd.isna(result.loc[0, "known_casualty_lower_bound"]))
        self.assertEqual(result["known_casualty_lower_bound"].iloc[1:].tolist(), [0, 2, 4, 0])
        self.assertTrue(pd.isna(result.loc[2, "total_victims_num"]))
        self.assertEqual(result.loc[1, "total_victims_num"], 0)

    def test_all_unknown_group_stays_unknown_and_missingness_is_counted(self):
        from gtd_cleaning import add_casualty_fields, casualty_summary
        frame = pd.DataFrame({"year": [2000, 2001, 2001], "region": ["X", "Y", "Y"],
                              "killed_number": [np.nan, 0, 2],
                              "wounded_number": [np.nan, 0, np.nan]})
        result = casualty_summary(add_casualty_fields(frame), ["year", "region"])
        self.assertTrue(pd.isna(result.loc[0, "killed_number"]))
        self.assertTrue(pd.isna(result.loc[0, "known_casualty_lower_bound"]))
        self.assertEqual(result.loc[1, "incidents"], 2)
        self.assertEqual(result.loc[1, "wounded_unknown"], 1)

    def test_invalid_casualty_counts_are_rejected(self):
        from gtd_cleaning import normalize_casualty_counts
        for value in (-1, float("inf"), "not a count"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "nkill"):
                    normalize_casualty_counts(pd.DataFrame({"nkill": [value], "nwound": [0]}))

    def test_empty_valid_frames_keep_schema(self):
        from gtd_cleaning import prepare_geography, add_casualty_fields
        geo = prepare_geography(pd.DataFrame(columns=["country_txt", "longitude", "latitude"]))
        counts = add_casualty_fields(pd.DataFrame(columns=["killed_number", "wounded_number"]))
        self.assertEqual(len(geo), 0)
        self.assertEqual(len(counts), 0)
        self.assertIn("coordinate_status", geo)
        self.assertIn("total_victims_num", counts)

    def test_missing_region_is_still_part_of_casualty_summary(self):
        from gtd_cleaning import add_casualty_fields, casualty_summary
        frame = pd.DataFrame({"region": [None], "killed_number": [0], "wounded_number": [1]})
        result = casualty_summary(add_casualty_fields(frame), ["region"])
        self.assertEqual(result["incidents"].tolist(), [1])
        self.assertEqual(result["known_casualty_lower_bound"].tolist(), [1])

    def test_empty_summary_grouping_is_rejected(self):
        from gtd_cleaning import casualty_summary
        with self.assertRaisesRegex(ValueError, "grouping"):
            casualty_summary(pd.DataFrame(), [])
