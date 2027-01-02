#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright 2018 Birkbeck College. All rights reserved.
#
# Licensed under the MIT license. See file LICENSE for details.
#
# Author(s): J.S. Pons

import logging
import math
import sys

import numpy as np


class ReactionProcessor:
    """
        Reaction Processor class. Consumes Reaction Time Series to compute related features.

        These values are recommended by the author of the pilot study :cite:`r-Kassavetis2015`. Check reference \
        for more details.

        window = 6 #seconds

        :Example:

        >>> import pdkit
        >>> rp = pdkit.ReactionProcessor()
        >>> rs = pdkit.ReactionTimeSeries().load(path_to_data, 'opdc_react')
        >>> rp.extract_features(rs)
    """

    def __init__(self, window=6):
        try:
            self.window = window  # secs
            logging.debug("ReactionProcessor init")
        except IOError as e:
            ierr = "({}): {}".format(e.errno, e.strerror)
            logging.error("ReactionProcessor I/O error %s", ierr)
        except ValueError as verr:
            logging.error("ReactionProcessor ValueError ->%s", str(verr))
        except Exception:
            logging.error("Unexpected error on ReactionProcessor init: %s", sys.exc_info()[0])

    def reaction_times(self, data_frame):
        """
            Compute mean press, release (raise), and total reaction times.

            Tracks stimulus visibility (``bVis``) and finger contact (``bPres``)
            transitions via a four-state machine (governed by ``ADR-0001``):

            - ``bVis`` rising edge (``False -> True``): records ``start_press``
              and begins awaiting the first valid finger press.
            - First ``bPres == True`` while ``bVis == True``: records press
              latency ``td - start_press``.
            - ``bVis`` falling edge (``True -> False``): if the participant
              pressed during the visible window, records ``start_raise`` and
              awaits the first finger release (``bPres == False`` on a
              subsequent non-visible row).
            - First ``bPres == False`` while awaiting release: records release
              latency ``td - start_raise`` and returns to idle so trailing
              non-visible idle rows are ignored.

            :param data_frame: the reaction time series data frame with ``td``,
                ``bVis``, and ``bPres`` columns
            :type data_frame: pandas.DataFrame
            :return press: mean time (s) from button visible until button pressed
                (``nan`` if no valid presses occurred)
            :rtype press: float
            :return raise: mean time (s) from button removed until button released
                (``nan`` if no valid releases occurred)
            :rtype raise: float
            :return total: sum of mean press and mean release reaction times (s)
                (``nan`` if either component is unavailable)
            :rtype total: float
        """
        visibleb = False
        awaiting_press = False
        pressed_in_trial = False
        awaiting_release = False
        start_time_to_press = None
        start_time_to_raise = None
        press_times = []
        raise_times = []

        for _index, row in data_frame.iterrows():
            td = float(row["td"])
            bvis = bool(row["bVis"])
            bpres = bool(row["bPres"])

            if not visibleb and bvis:
                # Stimulus appeared: begin a fresh trial
                visibleb = True
                awaiting_press = True
                pressed_in_trial = False
                awaiting_release = False
                start_time_to_press = td
            elif visibleb and not bvis:
                # Stimulus disappeared (checked BEFORE bPres so holds do not mask off-edge)
                visibleb = False
                awaiting_press = False
                if pressed_in_trial:
                    start_time_to_raise = td
                    awaiting_release = True
                else:
                    awaiting_release = False
                pressed_in_trial = False
            elif visibleb and bvis:
                if awaiting_press and bpres:
                    press_times.append(td - start_time_to_press)
                    awaiting_press = False
                    pressed_in_trial = True
                elif pressed_in_trial and not bpres:
                    logging.warning(
                        "In ReactionProcessor found finger raised in error while button visible. Ignoring action."
                    )
            else:
                # Button not visible (not visibleb and not bvis)
                if awaiting_release and not bpres:
                    raise_times.append(td - start_time_to_raise)
                    awaiting_release = False
                # Idle rows before first stimulus or after release are ignored cleanly

        press_t = float(np.mean(press_times)) if press_times else float("nan")
        raise_t = float(np.mean(raise_times)) if raise_times else float("nan")
        total = (
            press_t + raise_t
            if (math.isfinite(press_t) and math.isfinite(raise_t))
            else float("nan")
        )
        return press_t, raise_t, total

    def extract_features(self, data_frame, pre=""):
        """
            Extract press, release, and total reaction time features.

            :param data_frame: the reaction time series data frame
            :type data_frame: pandas.DataFrame
            :param pre: optional key prefix prepended to each feature name
            :type pre: str
            :return: dictionary containing ``mean_press_button_time``,
                ``mean_release_button_time``, and ``mean_total_reaction_time``
            :rtype: dict
        """
        try:
            p, r, t = self.reaction_times(data_frame)
            return {
                pre + "mean_press_button_time": p,
                pre + "mean_release_button_time": r,
                pre + "mean_total_reaction_time": t,
            }
        except Exception:
            logging.error("Error in ReactionProcessor while extracting features: %s", sys.exc_info()[0])
            return None
