# GoalHighlighter.AI

GoalHighlighter.AI cuts goal highlights from a football broadcast by reading the scoreboard. The reader runs on CPU. It does not need CUDA.

## What it does

- Samples the video a couple of times a second and locks a scoreboard crop.
- Reads the home and away scores, and ignores the match clock.
- Looks again only when the score digits change.
- Emits a goal when the same side is read as exactly +1 more than once.
- The opening score is the baseline, not a goal.
- Optional crowd-cheer check with `--require-audio`.

## Run

```bash
pip install -r requirements.txt
python -m unittest tests.test_scoreboard_ocr -v
python sports_highlights.py --image images/goalsie1.png
python sports_highlights.py --video match.mp4 --output highlights.mp4 --timeline scores.json
```

On a machine with NVIDIA decoding, add `--hwaccel cuda`. If that decoder is missing, ffmpeg is skipped and OpenCV reads the frames on CPU. The scoreboard crop itself stays on CPU either way.

`--roi x,y,w,h` fixes the scoreboard box. Values at most 1 are fractions of the frame. `--sample-fps` defaults to 2, `--confirmations` defaults to 2, `--pre-roll` defaults to 12 seconds, and `--clip-seconds` defaults to 18.

Tesseract is optional. Install `tesseract-ocr` and `pytesseract` only if the built-in glyph reader cannot see a score. The built-in reader uses the Liberation Sans Bold file in `fonts/`, so the same templates are used on every machine.

## Screenshots

<p align="center">
  <img src="images/goalsie1.png" width="450"/>
  <img src="images/goalsie1 (2).png" width="450"/>
  <img src="images/goalsie2(2).png" width="450"/>
</p>

Bring your own match video. None is stored in this repository.

## License

The highlight code in this repository is MIT. An earlier snapshot of this repo also contained Ultralytics YOLOv5 (AGPL-3.0) and its weight files. Those files are not part of the reader and have been removed.
