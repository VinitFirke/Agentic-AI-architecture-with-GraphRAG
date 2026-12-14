# Agentic AI architecture with GraphRAG

## Run the video action recognition (feature 06)

The laptop has the D435 camera and the window. kiserver runs the VLM (Qwen/Qwen3.5-9B on vLLM)
and the action server. They talk over a WebSocket through an SSH tunnel.

1. **kiserver, terminal 1: vLLM.** vLLM is in its own environment `~/vllm-env`.

   ```bash
   scripts/serve_vllm.sh                              # port 8020, 50 % of the GPU memory
   VLLM_PORT=8021 VLLM_GPU_MEM=0.4 scripts/serve_vllm.sh   # other port or memory
   curl 127.0.0.1:8020/v1/models                      # check: lists Qwen/Qwen3.5-9B
   ```

2. **kiserver, terminal 2: action server** (in `myenv`, with the `server` extra:
   `pip install -e ".[server]"`; it brings Ultralytics for the YOLOE detector, which needs torch
   with CUDA). The YOLOE weights go to `models/yoloe/` (see feature 08 below).

   ```bash
   python -m assembly_assistant.server.video_action_app
   ```

   It makes one warm-up call, then waits on `127.0.0.1:8766`. The log goes to
   `logs/video_actions_<time>.jsonl`.

3. **Laptop, terminal 1: tunnel.**

   ```bash
   ssh -N -L 8766:127.0.0.1:8766 <user>@kiserver
   ```

4. **Laptop, terminal 2: client.**

   ```bash
   python -m assembly_assistant.station.video_client
   ```

   The window shows the action large at the top (for example `PUSH - cube 82%`), or `PAUSE`
   when nothing moves. Finished actions are listed in the top right corner.
   Keys: `q` quit, `f` sampling fps (2 / 4 / 6 / 8, start 6), `w` window length
   (2 / 3 / 4 s, start 3), `d` detector on / off.

The settings (fps, window, motion thresholds, smoothing, `MIN_ACTION_CONFIDENCE`) are in
`src/assembly_assistant/server/config.py`; the prompt is in
`src/assembly_assistant/server/prompts.py`.

### Evaluation report (feature 07)

While you work, finished actions are sampled at random for an evaluation report (stratified
reservoir sampling: up to 3 per label). The window shows `SAMPLED for report: PUSH #2`, and the
sampled actions have a `*` in the history. An action answer below `MIN_ACTION_CONFIDENCE`
(0.70) does not vote; the status line then shows `(below 70%)`.

When you press `q`, kiserver builds the report (keep vLLM running: the frame ablation needs
about 4 s per sample):

```text
logs/eval_<time>/report.md          open it in VS Code (Markdown preview) on kiserver
logs/eval_<time>/s01_push_grid.jpg  the frames of each sample, red = the frames that mattered
```

The server terminal prints `Report written: ...` when it is done. Sampling and ablation
settings (`SAMPLES_PER_LABEL`, `SAMPLE_SEED`, `ABLATION_*`) are in `server/config.py`.

### YOLOE detector and GPU panel (feature 08)

Before each VLM call, YOLOE (open-vocabulary YOLO, Ultralytics) finds the hands and the objects
(`hand`, `cube`, `cylinder`, `rectangular block`) in the sampled frames. The VLM gets the same
frames with the boxes drawn on them and names only the action; the object name comes from the
detector (the object a hand touches in most frames). Press `d` to switch the detector off: then
the VLM works exactly as in feature 07 (plain frames, it names the object). The window shows
the boxes of the newest call, and on the left a GPU panel: kiserver GPU and utilization, the GPU
memory of our processes (vLLM + action server), and vLLM's KV-cache use.

YOLOE weights (once, on kiserver; `models/` is not in git):

```bash
mkdir -p models/yoloe && cd models/yoloe
python -c "from ultralytics import YOLOE; m = YOLOE('yoloe-26m-seg.pt'); m.get_text_pe(['hand'])"
```

This downloads `yoloe-26m-seg.pt` (70 MB) and its text encoder `mobileclip2_b.ts` (250 MB) into
`models/yoloe/`. The path is `YOLOE_MODEL` in `server/config.py`, with the other `DETECTOR_*`
settings.

The report's frame ablation now **drops** one frame pair at a time (no gray frames), and each
sample gives the p50 / p99 latency of the VLM calls of its action.

The local station app with MediaPipe hand tracking (features 01-02) still runs with
`python -m assembly_assistant.station.app`.

## Architecture and UML diagrams

**[Open the live diagrams for every branch](https://vinitfirke.github.io/Agentic-AI-architecture-with-GraphRAG/)**

Choose a branch from the dropdown to see its UML and architecture diagrams.
Every push rebuilds them, so they follow the code as features are added and merged.

Current `main`:

**Architecture**

![Architecture diagram of main](https://vinitfirke.github.io/Agentic-AI-architecture-with-GraphRAG/preview/architecture.svg)

**UML (modules and classes), one diagram per part**

![UML diagram of the server part of main](https://vinitfirke.github.io/Agentic-AI-architecture-with-GraphRAG/preview/uml_server.svg)

![UML diagram of the evaluation part of main](https://vinitfirke.github.io/Agentic-AI-architecture-with-GraphRAG/preview/uml_evaluation.svg)

![UML diagram of the station part of main](https://vinitfirke.github.io/Agentic-AI-architecture-with-GraphRAG/preview/uml_station.svg)

The UML is generated from the code in `src/assembly_assistant`, one diagram per subpackage
(`server`, `evaluation`, and `station` with the top-level modules such as `wire.py`). Archify
allows 13 rows of 3 boxes per class diagram, so one diagram for all code does not fit. The architecture diagram is
written by hand in `diagrams/architecture.json` on each branch. Both are rendered with
[Archify](https://github.com/tt-a1i/archify) by `.github/workflows/diagrams.yml`.
