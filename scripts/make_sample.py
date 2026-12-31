"""Write the short licensed sample clip used by the README."""

from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
FONT = ROOT / "fonts" / "LiberationSans-Bold.ttf"
OUT = ROOT / "samples" / "sample_match.mp4"
FPS = 8
SECONDS_BEFORE = 14
SECONDS_AFTER = 14


def board(home: int, away: int, minute: int, second: int) -> np.ndarray:
    image = Image.new("RGB", (960, 540), (40, 130, 45))
    draw = ImageDraw.Draw(image)
    draw.rectangle([40, 120, 920, 500], outline=(230, 230, 230), width=3)
    draw.ellipse([430, 250, 530, 350], outline=(230, 230, 230), width=3)
    draw.line([480, 120, 480, 500], fill=(230, 230, 230), width=3)
    draw.rectangle([0, 0, 960, 58], fill=(12, 12, 12))
    font = ImageFont.truetype(str(FONT), 32)
    draw.text(
        (16, 10),
        f"MANCITY  {home} - {away}  MANU    {minute:02d}:{second:02d}",
        fill=(255, 255, 255),
        font=font,
    )
    caption = ImageFont.truetype(str(FONT), 22)
    draw.text((24, 500), "GoalHighlighter sample  |  synthetic broadcast", fill=(240, 240, 240), font=caption)
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    raw = OUT.with_suffix(".avi")
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (960, 540))
    if not writer.isOpened():
        raise RuntimeError("could not open VideoWriter")
    total = (SECONDS_BEFORE + SECONDS_AFTER) * FPS
    for index in range(total):
        elapsed = index / FPS
        minute = int(elapsed) // 60
        second = int(elapsed) % 60
        if elapsed < SECONDS_BEFORE:
            frame = board(0, 0, minute, second)
        else:
            frame = board(1, 0, minute, second)
        writer.write(frame)
    writer.release()
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(raw),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(OUT),
    ]
    subprocess.run(command, check=True)
    raw.unlink(missing_ok=True)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
