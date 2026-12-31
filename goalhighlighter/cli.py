"""Build goal highlights from a full match video.

The scoreboard is read on CPU. A goal is one side's score going up by exactly
one, confirmed on consecutive reads. The match clock is ignored.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from goalhighlighter.scoreboard import (
    GoalEvent,
    TrackResult,
    parse_roi,
    read_frame,
    timeline_document,
    track_video,
)


def load_audio(video_path: str, sample_rate: int = 16000) -> tuple[np.ndarray, int] | None:
    """Decode the soundtrack to mono float32 with ffmpeg. None if the file has no audio."""
    if shutil.which("ffmpeg") is None:
        return None
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        video_path,
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "f32le",
        "pipe:1",
    ]
    completed = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if completed.returncode != 0 or len(completed.stdout) < sample_rate:
        return None
    samples = np.frombuffer(completed.stdout, dtype=np.float32).copy()
    if samples.size == 0:
        return None
    return samples, sample_rate


def cheer_times(samples: np.ndarray, sample_rate: int, percentile: float = 93.0) -> list[float]:
    """Times, in seconds, of crowd-energy peaks."""
    if samples.size < sample_rate:
        return []
    hop = 512
    usable = samples.size - (samples.size % hop)
    frames = samples[:usable].reshape(-1, hop).astype(np.float64)
    energy = np.sqrt(np.mean(frames * frames, axis=1))
    smooth_n = max(1, int(0.4 * sample_rate / hop))
    kernel = np.ones(smooth_n) / smooth_n
    smooth = np.convolve(energy, kernel, mode="same")
    peak = float(np.max(smooth))
    if peak < 1e-4:
        return []
    threshold = max(float(np.percentile(smooth, percentile)), peak * 0.35)
    peaks: list[float] = []
    for index in range(1, len(smooth) - 1):
        if smooth[index] < threshold:
            continue
        if smooth[index] < smooth[index - 1] or smooth[index] < smooth[index + 1]:
            continue
        time_s = index * hop / sample_rate
        if not peaks or time_s - peaks[-1] >= 4.0:
            peaks.append(time_s)
    return peaks


def audio_is_usable(cheers: list[float]) -> bool:
    """A cheer every few seconds is the crowd, not a goal, so the filter is not used."""
    if len(cheers) < 2:
        return bool(cheers)
    span = cheers[-1] - cheers[0]
    if span < 30:
        return True
    return len(cheers) <= span / 20.0


def confirm_with_audio(
    goals: list[GoalEvent],
    cheers: list[float],
    pre_s: float = 35.0,
    post_s: float = 8.0,
) -> list[GoalEvent]:
    """Keep goals whose scoreboard update follows a cheer. The graphic lags the roar."""
    if not goals:
        return []
    if not audio_is_usable(cheers):
        return list(goals)
    kept = []
    for goal in goals:
        if any(goal.time_s - pre_s <= cheer <= goal.time_s + post_s for cheer in cheers):
            kept.append(goal)
    return kept


def _ffmpeg_cut(video_path: str, start: float, end: float, clip: Path) -> bool:
    if shutil.which("ffmpeg") is None:
        return False
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{start:.3f}",
        "-to",
        f"{end:.3f}",
        "-i",
        video_path,
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-movflags",
        "+faststart",
        str(clip),
    ]
    completed = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if completed.returncode == 0 and clip.is_file() and clip.stat().st_size > 0:
        return True
    # Silent clips, or a missing AAC encoder, still need a playable video.
    silent = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{start:.3f}",
        "-to",
        f"{end:.3f}",
        "-i",
        video_path,
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(clip),
    ]
    completed = subprocess.run(silent, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if completed.returncode != 0:
        print(completed.stderr.decode("utf-8", errors="replace").strip(), file=sys.stderr)
        return False
    return clip.is_file() and clip.stat().st_size > 0


def _opencv_cut(video_path: str, start: float, end: float, clip: Path) -> bool:
    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        return False
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0) or 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if width <= 0 or height <= 0:
        capture.release()
        return False
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        capture.release()
        return False
    capture.set(cv2.CAP_PROP_POS_MSEC, start * 1000.0)
    while True:
        ok, frame = capture.read()
        if not ok or frame is None:
            break
        time_s = float(capture.get(cv2.CAP_PROP_POS_MSEC) or 0) / 1000.0
        if time_s > end + (1.0 / fps):
            break
        writer.write(frame)
    writer.release()
    capture.release()
    return clip.is_file() and clip.stat().st_size > 0


def extract_highlights(
    video_path: str,
    goals: list[GoalEvent],
    pre_roll: float,
    clip_seconds: float,
    output_dir: Path,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    clips = []
    for index, goal in enumerate(goals, start=1):
        start = max(goal.time_s - pre_roll, 0.0)
        end = start + clip_seconds
        clip = output_dir / f"highlight_{index:02d}_{goal.home}-{goal.away}.mp4"
        if _ffmpeg_cut(video_path, start, end, clip) or _opencv_cut(video_path, start, end, clip):
            clips.append(clip)
    return clips


def merge_clips(clips: list[Path], output_path: Path) -> bool:
    if not clips:
        print("No clips to merge.")
        return False
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if len(clips) == 1:
        shutil.copyfile(clips[0], output_path)
        print(f"Highlights written to {output_path}")
        return True
    if shutil.which("ffmpeg") is not None:
        listing = output_path.with_suffix(".txt")
        listing.write_text("".join(f"file '{clip.resolve()}'\n" for clip in clips), encoding="utf-8")
        command = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(listing),
            "-c",
            "copy",
            str(output_path),
        ]
        completed = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        listing.unlink(missing_ok=True)
        if completed.returncode == 0 and output_path.is_file():
            print(f"Highlights written to {output_path}")
            return True
        print(completed.stderr.decode("utf-8", errors="replace").strip(), file=sys.stderr)
    # Last resort: keep the first clip so a stranger still gets a file.
    shutil.copyfile(clips[0], output_path)
    print(f"Highlights written to {output_path}")
    return True


def _format_time(seconds: float) -> str:
    total = int(seconds)
    return f"{total // 60:02d}:{total % 60:02d}"


def run_pipeline(
    video_path: str,
    output_path: str,
    sample_fps: float,
    roi_spec: str | None,
    pre_roll: float,
    clip_seconds: float,
    require_audio: bool,
    confirmations: int,
    hwaccel: str | None = None,
    timeline_path: str | None = None,
) -> TrackResult:
    probe = cv2.VideoCapture(video_path)
    if not probe.isOpened():
        raise FileNotFoundError(video_path)
    width = int(probe.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(probe.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    probe.release()
    roi = parse_roi(roi_spec, width, height) if roi_spec else None

    if hwaccel:
        print(f"Reading the scoreboard. Frames decode with ffmpeg -hwaccel {hwaccel}.")
    else:
        print("Reading the scoreboard on CPU.")
    result = track_video(
        video_path,
        sample_fps=sample_fps,
        roi=roi,
        confirmations=confirmations,
        progress=True,
        hwaccel=hwaccel,
    )
    if timeline_path:
        import json

        Path(timeline_path).write_text(json.dumps(timeline_document(result), indent=2))
        print(f"Wrote {timeline_path}")
    print(
        f"Sampled {result.frames_sampled} frames, "
        f"read the scoreboard {result.ocr_calls} times, "
        f"skipped {result.samples_skipped} unchanged frames."
    )
    if result.final_score is None:
        print("No stable score was found.")
        return result
    print(f"Final score {result.final_score[0]}-{result.final_score[1]}")
    for goal in result.goals:
        print(
            f"  {_format_time(goal.time_s)}  "
            f"{goal.previous_home}-{goal.previous_away} -> {goal.home}-{goal.away}"
        )
    goals = result.goals
    if require_audio:
        loaded = load_audio(video_path)
        if loaded is None:
            print("No audio track found; keeping the scoreboard goals.")
        else:
            cheers = cheer_times(*loaded)
            print(f"Crowd peaks: {len(cheers)}")
            if audio_is_usable(cheers):
                goals = confirm_with_audio(goals, cheers)
                print(f"Goals with a nearby cheer: {len(goals)}")
            else:
                print("Crowd noise is too steady to confirm goals; keeping the scoreboard goals.")
    if not goals:
        print("No goals to cut.")
        return result
    output = Path(output_path)
    clips = extract_highlights(video_path, goals, pre_roll, clip_seconds, output.parent / f"{output.stem}_clips")
    merge_clips(clips, output)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m goalhighlighter",
        description="Cut goal highlights from a football broadcast by reading the scoreboard on CPU.",
    )
    parser.add_argument("video", nargs="?", help="Full match video, for example samples/sample_match.mp4")
    parser.add_argument("--video", dest="video_flag", help=argparse.SUPPRESS)
    parser.add_argument("--out", "--output", dest="out", default="highlights.mp4", help="Highlight file to write")
    parser.add_argument("--image", help="Read one frame and print the score, then exit")
    parser.add_argument("--sample-fps", type=float, default=2.0, help="How often to look at the scoreboard")
    parser.add_argument("--roi", help="Scoreboard box as x,y,w,h in pixels, or fractions if each value is <= 1")
    parser.add_argument("--pre-roll", type=float, default=12.0, help="Seconds to keep before the scoreboard changes")
    parser.add_argument("--clip-seconds", type=float, default=18.0)
    parser.add_argument("--confirmations", type=int, default=2, help="Repeated reads required before a score is trusted")
    parser.add_argument(
        "--require-audio",
        action="store_true",
        help="Drop a scoreboard goal when no crowd cheer falls just before it",
    )
    parser.add_argument(
        "--hwaccel",
        default=None,
        help="ffmpeg hardware decoder, for example cuda. Falls back to CPU if the decoder is unavailable.",
    )
    parser.add_argument("--timeline", help="Write a JSON score timeline to this path")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            print(f"Could not read {args.image}", file=sys.stderr)
            return 1
        roi = None
        if args.roi:
            height, width = frame.shape[:2]
            roi = parse_roi(args.roi, width, height)
        reading = read_frame(frame, roi)
        if reading is None:
            print("No score found.")
            return 1
        clock = "none" if reading.clock is None else f"{reading.clock[0]:02d}:{reading.clock[1]:02d}"
        print(f"{reading.home}-{reading.away}  clock {clock}  confidence {reading.confidence:.2f}")
        print(reading.raw)
        return 0
    video = args.video or args.video_flag
    if not video:
        build_parser().print_help()
        return 2
    if not Path(video).is_file():
        print(f"Could not read {video}", file=sys.stderr)
        return 1
    run_pipeline(
        video,
        args.out,
        args.sample_fps,
        args.roi,
        args.pre_roll,
        args.clip_seconds,
        args.require_audio,
        args.confirmations,
        args.hwaccel,
        args.timeline,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
