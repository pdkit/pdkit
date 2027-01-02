#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright 2018 Birkbeck College. All rights reserved.
#
# Licensed under the MIT license. See file LICENSE for details.
#
# Author(s): J.S. Pons

import unittest
from pdkit import validation as pv
import pdkit


class FTCloudUPDRSDataFrameValidator(pv.DataFrameValidator):
    column_num = 6
    row_num = 6
    td = pv.FloatColumnValidator('td', min_value=-1, max_value=1000)
    action_type = pv.FloatColumnValidator('action_type', min_value=0, max_value=1)
    x = pv.FloatColumnValidator('x', min_value=-1000, max_value=1000)
    y = pv.FloatColumnValidator('y', min_value=-1000, max_value=1000)
    x_target = pv.FloatColumnValidator('x_target', min_value=-1000, max_value=1000)
    y_target = pv.FloatColumnValidator('y_target', min_value=-1000, max_value=1000)


class FingerTappingProcessingTest(unittest.TestCase):
    def setUp(self):
        self.ftp = pdkit.FingerTappingProcessor()
        self.filename_cloudupdrs = './tests/data/finger_tapping_two_target_right_hand.csv'

    def tearDown(self):
        self.ftp = None

    def test_finger_tapping_cloudupdrs_data(self):
        self.wrong_data = './tests/data/finger_tapping_wrong_format.csv'
        ts = pdkit.FingerTappingTimeSeries().load(self.wrong_data, 'ft_cloudupdrs')
        validator = FTCloudUPDRSDataFrameValidator()
        self.assertEqual(False, validator.is_valid(ts))

    def test_finger_tapping_frequency(self):
        ts = pdkit.FingerTappingTimeSeries().load(self.filename_cloudupdrs, 'ft_cloudupdrs')
        freq, duration = self.ftp.frequency(ts)
        self.assertAlmostEqual(freq, 3.4455385342949314, places=11)

    def test_finger_tapping_mean_moving_time(self):
        ts = pdkit.FingerTappingTimeSeries().load(self.filename_cloudupdrs, 'ft_cloudupdrs')
        mmt, duration = self.ftp.mean_moving_time(ts)
        self.assertAlmostEqual(mmt, 136.75369458128074, places=11)

    def test_finger_tapping_mean_alnt_target_distance(self):
        ts = pdkit.FingerTappingTimeSeries().load(self.filename_cloudupdrs, 'ft_cloudupdrs')
        matd, duration = self.ftp.mean_alnt_target_distance(ts)
        self.assertAlmostEqual(matd, 485.6026612135999, places=12)

    def test_finger_tapping_incoordination_score(self):
        ts = pdkit.FingerTappingTimeSeries().load(self.filename_cloudupdrs, 'ft_cloudupdrs')
        inc_s, duration = self.ftp.incoordination_score(ts)
        self.assertAlmostEqual(inc_s, 1.26891638074699, places=12)

    def test_finger_tapping_kinesia_scores(self):
        ts = pdkit.FingerTappingTimeSeries().load(self.filename_cloudupdrs, 'ft_cloudupdrs')
        ks, duration = self.ftp.kinesia_scores(ts)
        self.assertEqual( ks , 204)

    def test_finger_tapping_akinesia_times(self):
        ts = pdkit.FingerTappingTimeSeries().load(self.filename_cloudupdrs, 'ft_cloudupdrs')
        at, duration = self.ftp.akinesia_times(ts)
        self.assertAlmostEqual(at, 0.15414705882352947, places=11)

    def test_finger_tapping_dysmetria_score(self):
        ts = pdkit.FingerTappingTimeSeries().load(self.filename_cloudupdrs, 'ft_cloudupdrs')
        ds, duration = self.ftp.dysmetria_score(ts)
        self.assertAlmostEqual(ds, 58.2339485875795, places=11)

    def test_finger_tapping_opdc_single_event_adr0004(self):
        """ADR-0004: single-event ft_opdc streams (action_type==1 only) extract cleanly."""
        import math
        import warnings
        import pandas as pd

        # 1. Analytical ground truth: 20 alternating taps every 0.25 s at (100,400) <-> (300,400)
        n = 20
        df = pd.DataFrame(
            {
                'td': [i * 0.25 for i in range(n)],
                'action_type': [1.0] * n,
                'x': [100.0 if i % 2 == 0 else 300.0 for i in range(n)],
                'y': [400.0] * n,
            }
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            feats = self.ftp.extract_features(df)

        self.assertEqual(len(caught), 0, f"Unexpected RuntimeWarnings: {[str(w.message) for w in caught]}")
        self.assertIsNotNone(feats)
        self.assertEqual(
            set(feats.keys()),
            {
                'frequency',
                'mean_moving_time',
                'incoordination_score',
                'mean_alnt_target_distance',
                'kinesia_scores',
                'akinesia_times',
            },
        )
        self.assertAlmostEqual(feats['mean_alnt_target_distance'], 200.0, places=9)
        self.assertAlmostEqual(feats['incoordination_score'], 0.0, places=12)
        self.assertEqual(feats['kinesia_scores'], n)
        self.assertTrue(math.isnan(feats['akinesia_times']))

        # 2. Bundled Track A OPDC finger-tapping fixture
        ts_opdc = pdkit.FingerTappingTimeSeries().load('./tests/parity/fixtures/opdc_ft.csv', 'ft_opdc')
        feats_opdc = self.ftp.extract_features(ts_opdc)
        self.assertIsNotNone(feats_opdc)
        self.assertGreater(feats_opdc['mean_alnt_target_distance'], 100.0)
        self.assertEqual(feats_opdc['kinesia_scores'], 60)


if __name__ == '__main__':
    unittest.main()