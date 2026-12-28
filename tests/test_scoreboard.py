"""Scoreboard reader: real broadcast frames, clock rejection, and CPU cost."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from goalhighlighter.cli import audio_is_usable, cheer_times, confirm_with_audio, main
from goalhighlighter.scoreboard import (
    GoalEvent,
    TrackResult,
    ffmpeg_sample_command,
    locate_scoreboard,
    parse_score_text,
    timeline_document,
    track_frames,
    track_video,
)

ROOT = Path(__file__).resolve().parents[1]
FONT = str(ROOT / "fonts" / "LiberationSans-Bold.ttf")
SAMPLE = ROOT / "samples" / "sample_match.mp4"


def _board(home: int, away: int, minute: int, second: int, jersey: int | None = None) -> np.ndarray:
    image = Image.new("RGB", (960, 540), (40, 130, 45))
    draw = ImageDraw.Draw(image)
    draw.rectangle([40, 120, 920, 500], outline=(230, 230, 230))
    draw.rectangle([0, 0, 960, 58], fill=(12, 12, 12))
    font = ImageFont.truetype(FONT, 32)
    draw.text(
        (16, 10),
        f"MANCITY  {home} - {away}  MANU    {minute:02d}:{second:02d}",
        fill=(255, 255, 255),
        font=font,
    )
    if jersey is not None:
        draw.text((430, 250), str(jersey), fill=(255, 255, 255), font=ImageFont.truetype(FONT, 72))
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


class ParseTextTests(unittest.TestCase):
    def test_glued_easyocr_style_line(self):
        reading = parse_score_text("MANCITY0-OMANU13:11")
        self.assertIsNotNone(reading)
        self.assertEqual(reading.score, (0, 0))
        self.assertEqual(reading.clock, (13, 11))

    def test_clock_formation_and_decimal_are_not_scores(self):
        self.assertIsNone(parse_score_text("13:11"))
        self.assertIsNone(parse_score_text("4-3-3"))
        self.assertIsNone(parse_score_text("xG 0.18"))
        self.assertIsNone(parse_score_text("ID 104"))

    def test_single_digit_colon_is_a_score(self):
        reading = parse_score_text("1:0")
        self.assertEqual(reading.score, (1, 0))
        self.assertIsNone(reading.clock)


class BroadcastFrameTests(unittest.TestCase):
    def test_sample_broadcasts(self):
        expected = {
            "images/goalsie1.png": (0, 0, 13, 11),
            "images/goalsie1 (2).png": (0, 0, 13, 11),
            "images/goalsie2(2).png": (1, 1, 36, 7),
        }
        for name, (home, away, minute, second) in expected.items():
            frame = cv2.imread(str(ROOT / name))
            self.assertIsNotNone(frame, name)
            located = locate_scoreboard(frame)
            self.assertIsNotNone(located, name)
            reading = located[1]
            self.assertEqual(reading.score, (home, away), reading.raw)
            self.assertIsNotNone(reading.clock, reading.raw)
            self.assertEqual(reading.clock[0], minute, reading.raw)
            self.assertEqual(reading.clock[1], second, reading.raw)


class TrackerTests(unittest.TestCase):
    def test_clock_ticks_are_not_goals_and_ocr_is_skipped(self):
        frames = [_board(0, 0, second // 2, (second * 7) % 60) for second in range(24)]
        frames += [_board(1, 0, 20, second) for second in range(8)]
        roi = (0, 0, 960, 58)
        result = track_frames(frames, fps=8, sample_fps=8, roi=roi, confirmations=2)
        self.assertEqual(len(result.goals), 1)
        self.assertEqual(result.goals[0].previous, (0, 0))
        self.assertEqual((result.goals[0].home, result.goals[0].away), (1, 0))
        self.assertEqual(result.final_score, (1, 0))
        self.assertLessEqual(result.ocr_calls, 6)
        self.assertGreater(result.samples_skipped, 15)
        self.assertLess(result.goals[0].time_s, 24 / 8 + 0.2)

    def test_opening_score_is_not_a_goal(self):
        frames = [_board(0, 0, 0, index) for index in range(6)]
        result = track_frames(frames, fps=5, sample_fps=5, roi=(0, 0, 960, 58))
        self.assertEqual(result.goals, [])
        self.assertEqual(result.final_score, (0, 0))

    def test_jump_of_two_is_not_emitted_as_a_goal(self):
        frames = [_board(0, 0, 0, 1)] * 4 + [_board(2, 0, 1, 0)] * 6
        result = track_frames(frames, fps=4, sample_fps=4, roi=(0, 0, 960, 58), confirmations=2, correction_hits=4)
        self.assertEqual(result.goals, [])
        self.assertEqual(result.final_score, (2, 0))

    def test_jersey_number_does_not_move_the_score(self):
        frames = [_board(0, 0, 10, index, jersey=9) for index in range(6)]
        frames += [_board(0, 0, 10, index, jersey=10) for index in range(6)]
        frames += [_board(0, 1, 12, index, jersey=10) for index in range(6)]
        result = track_frames(frames, fps=5, sample_fps=5, confirmations=2)
        self.assertEqual(len(result.goals), 1)
        self.assertEqual((result.goals[0].home, result.goals[0].away), (0, 1))

    def test_glitch_does_not_confirm(self):
        frames = [_board(0, 0, 1, 0)] * 4
        frames.append(_board(1, 0, 1, 2))
        frames += [_board(0, 0, 1, 3)] * 4
        result = track_frames(frames, fps=5, sample_fps=5, roi=(0, 0, 960, 58))
        self.assertEqual(result.goals, [])
        self.assertEqual(result.final_score, (0, 0))

    def test_one_frame_score_change_is_not_a_goal(self):
        frames = [_board(0, 0, 4, index) for index in range(4)]
        frames.append(_board(1, 0, 4, 5))
        frames += [_board(0, 0, 4, 6 + index) for index in range(4)]
        result = track_frames(frames, fps=5, sample_fps=5, roi=(0, 0, 960, 58), confirmations=2)
        self.assertEqual(result.goals, [])
        self.assertEqual(result.final_score, (0, 0))


class VideoAndAudioTests(unittest.TestCase):
    def test_track_video_on_a_short_file(self):
        frames = [_board(0, 0, 0, index % 60) for index in range(8)]
        frames += [_board(1, 0, 1, index) for index in range(8)]
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "match.avi")
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 8, (960, 540))
            self.assertTrue(writer.isOpened())
            for frame in frames:
                writer.write(frame)
            writer.release()
            result = track_video(path, sample_fps=4, roi=(0, 0, 960, 58), confirmations=2)
        self.assertEqual(len(result.goals), 1)
        self.assertEqual(result.final_score, (1, 0))
        self.assertLess(result.ocr_calls, result.frames_sampled)

    def test_cheer_times_line_up_in_seconds(self):
        sample_rate = 16000
        samples = np.zeros(sample_rate * 6, np.float32)
        burst_at = int(2.0 * sample_rate)
        samples[burst_at : burst_at + sample_rate // 5] = 0.8
        peaks = cheer_times(samples, sample_rate, percentile=90)
        self.assertTrue(peaks)
        self.assertTrue(any(abs(peak - 2.0) < 0.5 for peak in peaks))
        goal = GoalEvent(3.0, 0, 1, 0, 0, 0)
        quiet = GoalEvent(40.0, 0, 2, 0, 1, 0)
        self.assertTrue(audio_is_usable(peaks))
        kept = confirm_with_audio([goal, quiet], peaks, pre_s=5, post_s=2)
        self.assertEqual(kept, [goal])


class TimelineTests(unittest.TestCase):
    def test_cuda_hwaccel_is_placed_before_the_input(self):
        command = ffmpeg_sample_command("match.mp4", 2.0, "cuda")
        self.assertLess(command.index("-hwaccel"), command.index("-i"))
        self.assertEqual(command[command.index("-hwaccel") + 1], "cuda")

    def test_timeline_document_lists_goals_and_samples(self):
        result = TrackResult(
            goals=[GoalEvent(12.0, 24, 1, 0, 0, 0)],
            final_score=(1, 0),
            roi=(0, 0, 10, 10),
            ocr_calls=3,
            frames_sampled=4,
            samples_skipped=1,
            samples=[(0.0, (0, 0)), (12.0, (1, 0))],
        )
        document = timeline_document(result)
        self.assertEqual(document["final_score"], [1, 0])
        self.assertEqual(document["goals"][0]["previous"], [0, 0])
        self.assertEqual(document["samples"][1]["score"], [1, 0])


class CliTests(unittest.TestCase):
    def test_module_help_lists_out_flag(self):
        from goalhighlighter.cli import build_parser

        parser = build_parser()
        args = parser.parse_args(["samples/sample_match.mp4", "--out", "highlights.mp4"])
        self.assertEqual(args.video, "samples/sample_match.mp4")
        self.assertEqual(args.out, "highlights.mp4")

    def test_missing_video_exits_nonzero(self):
        self.assertEqual(main(["missing-match.mp4", "--out", "highlights.mp4"]), 1)

    @unittest.skipUnless(SAMPLE.is_file(), "sample clip is not in the checkout")
    def test_sample_clip_emits_one_goal(self):
        result = track_video(str(SAMPLE), sample_fps=2, confirmations=2)
        self.assertEqual(len(result.goals), 1, result.goals)
        self.assertEqual(result.goals[0].previous, (0, 0))
        self.assertEqual((result.goals[0].home, result.goals[0].away), (1, 0))
        self.assertEqual(result.final_score, (1, 0))


if __name__ == "__main__":
    unittest.main()
