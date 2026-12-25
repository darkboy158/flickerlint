# flickerlint

flickerlint checks AI-generated video for faults you only see in motion: flicker, stuck frames, slow brightness or colour drift, and bad joins between clips. It shows you the exact frames, so you can judge for yourself.

![Report for the demo clip: a flickering window and eight held frames, with the frames that show each fault](docs/report.png)

It runs on your computer, needs no graphics card and no AI model, and sends nothing anywhere. Use it from the command line, from Python, in ComfyUI, or from an AI agent through MCP.

## Why

An AI agent, or a person in a hurry, often checks a video by looking at a few still frames. Flicker does not show in a still. Simple difference checks have the opposite problem: they raise an alarm at every cut, camera move and flash.

flickerlint first follows the motion and finds the cuts, dissolves and fades. Then it measures what is left. When something looks like a fault but is probably meant, it says so. When it could not measure a stretch of the video, it says that too.

## Install

You need Python 3.10 or later.

```bash
pip install git+https://github.com/darkboy158/flickerlint
```

Try it on the demo clip:

```bash
git clone https://github.com/darkboy158/flickerlint
cd flickerlint
pip install .
python examples/demo_clip.py demo.mp4
flickerlint check demo.mp4 --html demo.html
```

## Use it

```bash
flickerlint check shot.mp4                  # a video, or a folder of numbered images
flickerlint check shot.mp4 --html shot.html # a page with the frames of each finding
flickerlint join part1.mp4 part2.mp4        # does the second clip continue the first?
flickerlint loop loop.mp4                   # does the end meet the start?
```

| Verdict | Exit code | Meaning |
|---|---|---|
| PASS | 0 | No limit was crossed in the parts that were measured. It does not mean the video is good. |
| FAIL | 1 | A limit was crossed. The report shows where. |
| REVIEW | 2 | This may be a fault or intended, such as a flash or a slow light change. A person should look. |
| none | 3 | The file could not be read, or the command was wrong. |

If a strobe or a freeze is meant to be there, leave it out with `--ignore 2.0-2.5` (seconds). Use `--max-drift 3` to turn slow drift into a FAIL.

### From an AI agent (MCP)

This part needs Python 3.11 or later.

```bash
pip install "flickerlint[mcp] @ git+https://github.com/darkboy158/flickerlint"
claude mcp add flickerlint -- flickerlint mcp
```

For other apps, copy [`examples/mcp_config.json`](examples/mcp_config.json). The agent gets three tools: `check_clip`, `show_finding` (returns the frames as pictures) and `compare_join`.

### In ComfyUI

Clone this repository into `ComfyUI/custom_nodes` and restart. Add the node **Flickerlint: Check Video**, or open [`examples/comfyui_workflow.json`](examples/comfyui_workflow.json). It takes the frames of a video and gives back a report, a passed value and pictures of the evidence.

### From Python

```python
from flickerlint import check

report = check("shot.mp4")
print(report.verdict)
for finding in report.findings:
    print(finding.kind, finding.start_time, finding.message)
```

`check_frames` takes frames straight from a model, before anything is saved. See [`examples/check_generated_frames.py`](examples/check_generated_frames.py). To stop a build when a clip fails, see [`examples/check_in_ci.yml`](examples/check_in_ci.yml).

## What it looks for

| Check | A fault | Not a fault |
|---|---|---|
| Flicker | the whole picture, or one area, gets brighter and darker again and again | cuts, fades, light that changes smoothly. One single flash is a REVIEW |
| Held frames | the picture stops and jumps on while the shot is moving | animation on twos or threes, 24 fps inside a 30 or 60 fps file, still shots |
| Drift | brightness, colour or contrast slides away over a shot | reported as REVIEW, because a slow light change may be meant |
| Joins and loops | a step in brightness, colour or motion, or repeated frames | a clean continuation |

It does **not** check hands, faces, identity, text, sound, jerky camera moves, or whether the video matches its prompt.

## How well it works

The benchmark in [`bench/`](bench) draws short clips with known faults, next to harmless clips that look similar. The limits were tuned on a separate set. This is the result on 125 clips the tool had not seen, run once on the finished version:

| | flickerlint | Simple difference check |
|---|---|---|
| Planted faults found | 65 of 67 | 23 of 67 |
| Harmless clips marked FAIL | 2 of 60 | 32 of 60 |
| Harmless clips marked REVIEW | 4 of 60 | not used |

Of the 65 faults found, 40 were a FAIL and 25 a REVIEW. The two missed faults were both texture flicker ("boiling"), of medium strength. The two false alarms were a lightning clip and a moving light. The simple check is a short script of our own ([`baseline.py`](bench/baseline.py)), not another tool.

**Read these numbers with care.** Every clip is a drawing made by code, not real AI video, so they show that the tool can handle these patterns. They do not show how often it is right on real clips. Both sets also come from the same drawing code. In a separate batch of 44 drawn faults with random settings (not in this repository), it found 36, and only 5 of the 10 stuck-frame faults among them.

Run it yourself with `python -m bench.run --set holdout`.

### What it can miss

- Faint, irregular flicker of about 1 to 1.5 percent, one slow dip in brightness, and flicker during very fast camera moves
- Wobbling outlines, objects that change shape, and a camera that jerks
- Faults in very small areas, under about 0.3 percent of the picture
- Stuck frames in slow zooms, under heavy grain or with strong compression
- Drift in very short or very fast shots

We also tried it on two real AI clips, and it passed both. It should not have been so kind. The first has one slow dip in brightness, and in the second the camera lurches and a wall smears. flickerlint has no check for these yet.

### Speed

About three times faster than real time for a 1080p, 24 fps file on a 12-core desktop processor (Ryzen 9 5900X). With one core it can be slower than real time. 4K was not tested.

## How it works

1. Each frame is measured on a small copy (384 pixels on the long side).
2. Motion is found for each block and removed, so a camera move does not count as a brightness change.
3. Cuts, dissolves and fades are found first, and flicker and drift are not measured across them.
4. What stays is followed in small tiles over time. Changes that swing up and down count as flicker, and changes that add up count as drift.
5. When most of the picture could not be followed, for example because it moves too fast, the report lists it under "Not measured".

The main limits are in [`settings.py`](src/flickerlint/settings.py), each with a short explanation.

## Help improve it

The most useful thing you can send is a clip where flickerlint is wrong, with the frame numbers. Please send only clips you have the right to share.

```bash
pip install -e ".[dev,mcp]"
python -m pytest
```

## Who made it

Made by Haji Gadirov, a CG supervisor in film and games, and built with [Claude Code](https://claude.com/claude-code). MIT licence.
