"""VLM prompt text (features 06, 08, 09). Only text and its version, no logic.

Change the version with every change of the text: each log run_start line has it. The v1 / v2
prompts of features 06-08 stay here, so tools/eval_demos.py can compare old and new.
"""

from typing import NamedTuple


class Prompt(NamedTuple):
    version: str
    system: str
    user: str


_INTRO = """\
You see a short video from a camera that looks down at a table. A worker moves objects on the
table with their hands. The objects are cubes, cylinders and rectangular blocks.
Look only at the hands and at the object that the hands touch. Ignore everything else.
"""

# Feature 08: the frames have boxes from YOLOE; the object name comes from the detector, so the
# model names only the action.
_INTRO_BOXES = """\
You see a short video from a camera that looks down at a table. A worker moves objects on the
table with their hands. A detector has already found the hands and the objects and drew a box
with a label around each one: "hand" boxes are the hands, the other boxes are the objects
(cube, cylinder, rectangular block). Do not search for objects yourself; use the boxes.
Look only at what a hand does to a boxed object. Ignore everything else.
"""

_LABELS = """\
Name the action that the hands do at the END of the video. Use exactly one label:
- pick_up: a hand grasps an object and lifts it from the table.
- place: a hand that holds an object puts it down on the table and lets it go.
- push: a hand pushes or slides an object along the table; the object is not lifted.
"""

_ROTATE_OLD = """\
- rotate: a hand turns an object; the object stays at about the same position.
"""

# Feature 09: turning an object in the hand, in the air, is also rotate.
_ROTATE = """\
- rotate: a hand turns an object, so that another side of it points to the camera or it points
  in another direction. The object lies on the table or is held in the hand in the air.
"""

_NONE = """\
- none: the hands do not touch an object, they only move in the air, or you are not sure.
"""

_OBJECT = "Also name the object: cube, cylinder, rectangular_block, or unknown.\n"
_JSON = "Answer only with JSON."

_USER = "Which action do the hands do at the end of this video? Answer with JSON."
_USER_BOXES = (
    "Which action does a hand do to a boxed object at the end of this video? Answer with JSON."
)

PROMPT_V1 = Prompt(
    "video_action.v1", _INTRO + _LABELS + _ROTATE_OLD + _NONE + _OBJECT + _JSON, _USER
)
PROMPT_V2_BOXES = Prompt(
    "video_action.v2_boxes", _INTRO_BOXES + _LABELS + _ROTATE_OLD + _NONE + _JSON, _USER_BOXES
)

# The prompts of the live app (feature 09)
PROMPT = Prompt("video_action.v3", _INTRO + _LABELS + _ROTATE + _NONE + _OBJECT + _JSON, _USER)
PROMPT_BOXES = Prompt(
    "video_action.v3_boxes", _INTRO_BOXES + _LABELS + _ROTATE + _NONE + _JSON, _USER_BOXES
)

# Demonstrations (feature 09): recorded example videos with their label, before the live video
DEMOS_VERSION = "demos.v1"
DEMOS_INTRO = (
    "First you see example videos, recorded at this table, each with its correct action. "
    "They show what the actions look like here. They are not the video you have to judge."
)
DEMO_TEXT = "Example video {number}. The correct action is: {label}."
LIVE_INTRO = "Now the video you have to judge. Judge only what happens in this video."
