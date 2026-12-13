"""Server settings for feature 06 (video action recognition on kiserver).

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
VLM_TOP_LOGPROBS = 5  # alternatives per output token, in the log

# Sampling: uniform, fixed fps over the newest window (server/sampler.py).
# fps x window frames per call; the keys f and w on the laptop switch them live.
SAMPLE_FPS = 4
WINDOW_S = 3
FPS_CHOICES = (2, 4, 8)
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

# Log (logs/ is in .gitignore)
LOG_DIR = PROJECT_ROOT / "logs"
