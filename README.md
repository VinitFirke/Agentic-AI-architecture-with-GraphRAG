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

The settings (fps, window, motion thresholds, smoothing) are in
`src/assembly_assistant/server/config.py`; the prompt is in
`src/assembly_assistant/server/prompts.py`.

The local station app with MediaPipe hand tracking (features 01-02) still runs with
`python -m assembly_assistant.station.app`.

## Architecture and UML diagrams

**[Open the live diagrams for every branch](https://vinitfirke.github.io/Agentic-AI-architecture-with-GraphRAG/)**

Choose a branch from the dropdown to see its UML and architecture diagrams.
Every push rebuilds them, so they follow the code as features are added and merged.

Current `main`:

**Architecture**

![Architecture diagram of main](https://vinitfirke.github.io/Agentic-AI-architecture-with-GraphRAG/preview/architecture.svg)

**UML (modules and classes)**

![UML diagram of main](https://vinitfirke.github.io/Agentic-AI-architecture-with-GraphRAG/preview/uml.svg)

The UML is generated from the code in `src/assembly_assistant`. The architecture diagram is
written by hand in `diagrams/architecture.json` on each branch. Both are rendered with
[Archify](https://github.com/tt-a1i/archify) by `.github/workflows/diagrams.yml`.
