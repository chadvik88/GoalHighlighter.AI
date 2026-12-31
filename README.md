# GoalHighlighter.AI

GoalHighlighter.AI cuts goal highlights from a football broadcast by reading the scoreboard on CPU.

## Demo

The sample clip starts at 0-0. At 00:14 the home score goes to 1-0, and the clipper writes an 18-second highlight.

![Sample highlight: scoreboard moves from 0-0 to 1-0](samples/demo.gif)

Expected output: [samples/expected_highlights.mp4](samples/expected_highlights.mp4)

## Install

Python 3.10 or newer. ffmpeg is recommended for cutting the highlight file; OpenCV can still write a silent clip if ffmpeg is missing.

```bash
git clone https://github.com/chadvik88/GoalHighlighter.AI.git
cd GoalHighlighter.AI
pip install -r requirements.txt
```

On Debian or Ubuntu, install ffmpeg with `sudo apt-get install ffmpeg`.

## One command

```bash
python -m goalhighlighter path/to/match.mp4 --out highlights.mp4
```

A goal is one side's score going up by exactly one, confirmed on consecutive reads. The match clock is ignored. The opening score is the baseline, not a highlight.

## Sample

The repo includes a 28-second synthetic broadcast, [samples/sample_match.mp4](samples/sample_match.mp4). It is generated frames, not match footage, and is covered by [samples/LICENSE.txt](samples/LICENSE.txt).

```bash
python -m goalhighlighter samples/sample_match.mp4 --out highlights.mp4
```

That run should print `0-0 -> 1-0` near `00:14` and write `highlights.mp4`.

## Tests

```bash
python -m unittest tests.test_scoreboard -v
```

## License

This project stays under the existing [AGPL-3.0](LICENSE) license. The bundled Liberation Sans Bold font is under the SIL Open Font License in [fonts/OFL.txt](fonts/OFL.txt).
