from __future__ import annotations

import argparse
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import colorize_video  # noqa: E402


class ShotColourMethodTests(unittest.TestCase):
    def test_only_shots_that_differ_from_the_project_method_are_overridden(self):
        rows = [{"colour_method": ""}, {"colour_method": "LTX"}, {"colour_method": "colormnet"}, {}]
        self.assertEqual(colorize_video.shot_methods(rows, "colormnet"), {1: "ltx"})

    def test_unknown_method_is_refused(self):
        with self.assertRaises(RuntimeError):
            colorize_video.shot_methods([{"colour_method": "sepia"}], "colormnet")

    def test_clip_row_moves_reference_frames_with_the_clip(self):
        extras = json.dumps([{"selected_frame": "130", "source_reference": "a.png", "color_reference": "b.png", "prompt": "p"}])
        row = {"start_frame": "100", "end_frame": "150", "selected_frame": "120", "fade_to_next": "true",
               "crossfade_seconds": "0.5", "colour_method": "ltx", "additional_references": extras, "prompt": "x"}
        local = colorize_video.shot_clip_row(row, 97, 56, 24000 / 1001)
        self.assertEqual((local["start_frame"], local["end_frame"], local["selected_frame"]), ("0", "56", "23"))
        self.assertEqual(json.loads(local["additional_references"])[0]["selected_frame"], "33")
        self.assertEqual((local["fade_to_next"], local["colour_method"], local["prompt"]), ("false", "", "x"))

    def test_colour_method_column_does_not_make_cached_segments_stale(self):
        base = {"start_frame": "0", "end_frame": "10", "color_reference": __file__}
        with_column = {**base, "colour_method": ""}
        self.assertEqual(colorize_video.shot_input_signature(base)["row"], colorize_video.shot_input_signature(with_column)["row"])

    def test_override_settings_are_signed_per_shot(self):
        args = colorize_video.build_parser().parse_args(["--manifest", "m.csv", "--method", "colormnet"])
        sig = colorize_video.shot_methods_signature(args, {2: "cmnet2"})
        self.assertEqual(list(sig), ["2"])
        self.assertEqual(sig["2"]["method"], "cmnet2")


if __name__ == "__main__":
    unittest.main()
