# Project instructions

## Diagrams

- The UML diagrams (one per subpackage: server, vlm, evaluation, perception, demos, station + top-level modules) are
  generated from `src/assembly_assistant` by `tools/diagrams/build_uml.py`. Do not edit them by
  hand. A part may have at most 13 rows of 3 boxes; if one gets too big, split it further.
- `diagrams/architecture.json` is the hand-written architecture diagram (Archify `architecture`
  format). When a change adds, removes, renames or rewires a component, update this file in the
  same branch and commit, so that every component and connection matches the code.
- Check the file before committing:
  `node <archify checkout>/archify/bin/archify.mjs validate architecture diagrams/architecture.json --quality standard`
- `.github/workflows/diagrams.yml` publishes the diagrams of every branch to GitHub Pages
  (branch `gh-pages`). Do not commit to `gh-pages` by hand.
