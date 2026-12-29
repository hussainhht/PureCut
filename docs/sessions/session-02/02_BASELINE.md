# Reproduction baseline

Session 02 started with a clean main tracking origin/main at 981885fa1f8b276c07ff3712dd4d95568b369fc7. Created engineering/session-02 there. No pending changes, reset, private media copy or remote write.

Windows, Ryzen 7 5700U, 16 logical CPUs, integrated Radeon. Visible RAM 16,086,964 KiB, initially free 4,493,120 KiB. C drive free 34,434,465,792 bytes. ONNX Runtime 1.32.0 reported CPU and Azure, with no DirectML or CUDA provider. Inference stayed local. FilmCraft CLI was present.

[Session 01](../session-01/SESSION_REPORT.md) measured a 58.7% reduction for 365 grouped blur checks. The arithmetic checks out against [the timings](../session-01/BENCHMARKS.md). That long private test was not rerun. Sampling gaps, residual shapes, insufficient independent audio evidence and missing human story labels remain. See [cause analysis](03_ROOT_CAUSE_ANALYSIS.md).

The opening standard run with FilmCraft passed 547 tests with five model cases skipped in 192.24 s. The five model cases passed separately in 163.81 s. New tests were being added during the second collection. [Final checks](14_TEST_RESULTS.md) cover the integrated tree. [Performance](12_PERFORMANCE_BENCHMARKS.md) includes a separate archived-source comparison.
