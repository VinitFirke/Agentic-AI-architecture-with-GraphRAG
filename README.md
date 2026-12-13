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
   `pip install -e ".[server]"`).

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
   Keys: `q` quit, `f` sampling fps (2 / 4 / 8), `w` window length (2 / 3 / 4 s).

The settings (fps, window, motion thresholds, smoothing, `MIN_ACTION_CONFIDENCE`) are in
`src/assembly_assistant/server/config.py`; the prompt is in
`src/assembly_assistant/server/prompts.py`.

### Evaluation report (feature 07)

While you work, finished actions are sampled at random for an evaluation report (stratified
reservoir sampling: up to 3 per label). The window shows `SAMPLED for report: PUSH #2`, and the
sampled actions have a `*` in the history. An action answer below `MIN_ACTION_CONFIDENCE`
(0.70) does not vote; the status line then shows `(below 70%)`.

When you press `q`, kiserver builds the report (keep vLLM running: the frame ablation needs
about 2 s per sample):

```text
logs/eval_<time>/report.md          open it in VS Code (Markdown preview) on kiserver
logs/eval_<time>/s01_push_grid.jpg  the frames of each sample, red = the frames that mattered
```

The server terminal prints `Report written: ...` when it is done. Sampling and ablation
settings (`SAMPLES_PER_LABEL`, `SAMPLE_SEED`, `ABLATION_*`) are in `server/config.py`.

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
