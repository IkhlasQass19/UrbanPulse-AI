# 2027 roadmap

## UrbanPulse AI · May–June 2027

UrbanPulse already has fleet views, scored failure risk, upload and background training. Its FD001 endpoint classifier caught 14 of 16 positives with three false positives. Use its workflow to explore how a fleet operator would prioritize limited inspection slots over time. [Held-out evaluation](https://github.com/IkhlasQass19/UrbanPulse-AI/blob/main/reports/fd001-evaluation.md) · [Data management](https://github.com/IkhlasQass19/UrbanPulse-AI#bring-sensor-data)

- **May.** Establish a time-aware fleet backtest and preserve the existing endpoint report. Add upload fixtures for missing channels and duplicate timestamps. Make training retries idempotent and expose dataset and model lineage in the job result.
- **June.** Add a weekly inspection queue with a configurable capacity, scoring horizon and CSV export. Compare the existing risk ranking with age-based and RUL-based scheduling under the same capacity. Report missed simulated failures, lead time and inspection burden. If time permits, validate the workflow on a multi-condition C-MAPSS subset.
- **Release gate.** Run a documented upload-to-planning walkthrough on a sample fleet. The same input, model version and policy settings produce the same queue. Publish the backtest assumptions and trade-offs.

[Full 2027 portfolio calendar](https://github.com/IkhlasQass19/IkhlasQass19/blob/main/ROADMAP.md)

After the release, review issues, CI failures, and dependency updates monthly. Re-run the demo or benchmark smoke test each quarter.
