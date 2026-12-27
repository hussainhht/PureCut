# PureCut for agents

**To clean a video:** read `skills/purecut/SKILL.md` and follow it. It says which commands to run and when to read which
other skill. If your agent does not load skills on its own, `purecut route "THE REQUEST" --video "FILE"` prints the
commands in order with the path of the instructions for each step. Everything works through the `purecut` command with
`--json` output; no provider, plugin or MCP server is needed.

**To change the code of PureCut:**

- Setup: `python -m venv .venv`, then `pip install -e ".[all,dev]"` inside it. Tests: `python -m pytest -n 4`.
  Tests that need the local models: `python -m pytest --run-models`. Tests that need FilmCraft: set `PURECUT_FILMCRAFT`.
- `src/purecut/core` has no knowledge of any AI model. Detectors only write signals; `core/planner.py` is the only place
  that turns signals into edits, with the rules from `policies/purecut-policy-v1.json`. The renderer only follows the edit list.
- All times are seconds since the start of the container. Do not calculate frames from the frame rate, use `FrameTable`. To read from
  frame i on, use `FrameTable.begin(i)`, never your own `-ss`: it is also right for files with damaged time stamps.
- Never weaken: the original is never written to; profanity rule R6 cannot be switched off; a lost track hides more, not
  less; uncertain is reported as uncertain.
- Raise `SCAN_VERSION`, `TRACK_VERSION`, `RENDER_VERSION` and the like when a change makes cached results wrong.
- Test media must be generated or clearly licensed. No explicit media in the repository, not even as a test.
