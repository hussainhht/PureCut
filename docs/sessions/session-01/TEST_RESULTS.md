# Test results

The initial full run passed 546 with five model tests skipped. The final standard run passed 547 with five model tests skipped in 134.19 seconds using four workers. The five skipped tests then passed in 87.45 seconds with models enabled, 547 deselected. Across both final runs, 552 distinct tests passed, zero failed and zero were left skipped. FilmCraft was supplied through PURECUT_FILMCRAFT.

```powershell
$env:PURECUT_FILMCRAFT = (Resolve-Path .tools/filmcraft/filmcraft-cli.exe).Path
.venv/Scripts/python.exe -m pytest -n 4 -q -rs
.venv/Scripts/python.exe -m pytest --run-models -m models -q -rs
```

Regression files cover nine temporal cases, twelve metric cases and eight review cases. An existing verify test also checks repeated fresh calls. Tests include synthetic tone and random waveform defects, card replay, exact grouped frame reads, a scripted classifier that triggers review without writing edits, snapshot selection and correction limits. Negative controls failed before fixes. The installed-model tests use FLEURS in three languages, Windows speech alignment and invented story scenes.

The benchmark executes full analysis, planning, tracking, FFmpeg rendering and verification on a synthetic 16-second clip with model inference and injected reference signals. The long output was sampled, measured for blur and compared for edited audio. No full second end-to-end run of private media, manual viewing, manual listening, commercial packaging test or cross-platform validation was performed.
