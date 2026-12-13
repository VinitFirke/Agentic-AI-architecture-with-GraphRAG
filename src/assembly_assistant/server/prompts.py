"""VLM prompt text (feature 06). Only text and its version, no logic.

Change PROMPT_VERSION with every change of the text: each log run_start line has it.
"""

PROMPT_VERSION = "video_action.v1"

SYSTEM_PROMPT = """\
You see a short video from a camera that looks down at a table. A worker moves objects on the
table with their hands. The objects are cubes, cylinders and rectangular blocks.
Look only at the hands and at the object that the hands touch. Ignore everything else.
Name the action that the hands do at the END of the video. Use exactly one label:
- pick_up: a hand grasps an object and lifts it from the table.
- place: a hand that holds an object puts it down on the table and lets it go.
- push: a hand pushes or slides an object along the table; the object is not lifted.
- rotate: a hand turns an object; the object stays at about the same position.
- none: the hands do not touch an object, they only move in the air, or you are not sure.
Also name the object: cube, cylinder, rectangular_block, or unknown.
Answer only with JSON."""

USER_TEXT = "Which action do the hands do at the end of this video? Answer with JSON."
