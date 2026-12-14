"""Server settings for features 06-08 (video action recognition on kiserver, report, YOLOE).

Plain constants, no logic.
"""

from assembly_assistant.station.config import PROJECT_ROOT  # noqa: F401  (re-exported)

# WebSocket server: only reachable through the SSH tunnel
WS_HOST = "127.0.0.1"
WS_PORT = 8766  # 8765 is used by scripts/serve_pipeline.py on kiserver
WS_MAX_MESSAGE_BYTES = 4 * 1024 * 1024

# VLM: Qwen3.5-9B on vLLM (scripts/serve_vllm.sh), OpenAI-compatible API, LangChain ChatOpenAI
VLLM_BASE_URL = "http://127.0.0.1:8020/v1"
VLM_MODEL = "Qwen/Qwen3.5-9B"
VLM_TEMPERATURE = 0.0
VLM_TIMEOUT_S = 30.0
VLM_MAX_TOKENS = 32  # the JSON answer needs about 15 tokens
# Alternatives per output token. 5 = all 5 labels at the action token (the JSON rule allows only
# these 5), so the report gets the probability of every label (feature 07).
VLM_TOP_LOGPROBS = 5

# Sampling: uniform, fixed fps over the newest window (server/sampler.py).
# fps x window frames per call; the keys f and w on the laptop switch them live.
SAMPLE_FPS = 6  # feature 08: 6 fps x 3 s = 18 frames per call
WINDOW_S = 3
FPS_CHOICES = (2, 4, 6, 8)
WINDOW_CHOICES = (2, 3, 4)
BUFFER_MS = 4000  # frames kept on the server; must be >= the largest window

# Motion check (server/motion.py): frame difference on a small gray image, no MediaPipe
MOTION_WIDTH = 160
MOTION_HEIGHT = 120
MOTION_BLUR = 5  # Gaussian kernel size (odd), against camera noise
MOTION_PIXEL_DIFF = 18  # gray value change (0..255) for a pixel to count as changed
MOTION_AREA = 0.002  # part of the pixels that changed for a moving frame (0.2 %)
MOTION_ON_FRAMES = 3  # moving frames in a row to switch motion on (~0.1 s)
MOTION_OFF_MS = 800  # no moving frame for this long switches motion off

# Label smoother (server/smoother.py)
SMOOTH_CALLS = 3  # shown label = majority of the last SMOOTH_CALLS calls
SMOOTH_MAJORITY = 2  # calls with the same label for a majority
HISTORY_LEN = 8  # finished actions shown on the laptop
# An answer pick_up / place / push / rotate below this confidence does not vote (it is
# ignored; the label on screen stays). A none answer always votes. 0 = every answer votes.
MIN_ACTION_CONFIDENCE = 0.70

# Evaluation report (feature 07, evaluation/reservoir.py + evaluation/report.py), written to
# logs/eval_<time>/ when the laptop disconnects
SAMPLES_PER_LABEL = 3  # stratified reservoir sampling: up to 3 finished actions per label
SAMPLE_SEED: int | None = None  # None = new seed from the clock (written in the report)
ABLATION_ENABLED = True  # drop one frame pair at a time and ask the VLM again
ABLATION_MARK_TOP = 2  # frame pairs with the largest confidence drop get a red border
REPORT_COLUMNS = 6  # frames per row in the grid image (6 fps: one row per second)
REPORT_TILE_WIDTH = 320  # width of one frame in the grid image (height keeps the aspect)

# Detector (feature 08, perception/detector.py): YOLOE (Ultralytics, open vocabulary) on the sampled
# frames of each call, before the VLM. Boxes are drawn on the frames the VLM gets; the object
# name comes from the detector. The laptop key d switches it on/off; this is the start value.
DETECTOR_ENABLED = True
YOLOE_MODEL = PROJECT_ROOT / "models" / "yoloe" / "yoloe-26m-seg.pt"
DETECTOR_HAND = "hand"
# Text prompt of each object class -> object label of the VLM schema
DETECTOR_OBJECTS = {
    "cube": "cube",
    "cylinder": "cylinder",
    "rectangular block": "rectangular_block",
}
DETECTOR_CONF = 0.25  # minimum box confidence
DETECTOR_TOUCH_MARGIN = 10  # px: a hand box grown by this touches an object box it overlaps
DETECTOR_IMGSZ = 640
DETECTOR_DEVICE = "cuda:0"
BOX_COLORS = {  # BGR, drawn on the VLM frames and on the laptop
    "hand": (0, 255, 255),  # yellow
    "cube": (255, 120, 0),  # blue
    "cylinder": (0, 200, 0),  # green
    "rectangular_block": (255, 0, 255),  # magenta
}
BOX_THICKNESS = 2

# GPU panel (feature 08, perception/gpu_monitor.py): sent to the laptop every GPU_STATS_S
GPU_INDEX = 0
GPU_STATS_S = 1.0
VLLM_METRICS_URL = VLLM_BASE_URL.removesuffix("/v1") + "/metrics"  # vllm:kv_cache_usage_perc

# Log (logs/ is in .gitignore)
LOG_DIR = PROJECT_ROOT / "logs"
