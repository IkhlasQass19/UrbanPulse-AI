import { useEffect, useRef, useState } from "react";
import {
  ArrowUpFromLine,
  Boxes,
  ClipboardList,
  Database,
  FileText,
  Play,
  SquareStack,
} from "lucide-react";
import { Dataset, Job, number, request, useLatest } from "./api";
import { ErrorBox, Panel } from "./components";
import { RecordView } from "./Analysis";

export function DataPage({
  ds,
  onUpload,
  onTrained,
  busyJob,
  setJob,
}: {
  ds: Dataset;
  onUpload: (d: Dataset) => void;
  onTrained: () => void;
  busyJob: Job | null;
  setJob: (j: Job | null) => void;
}) {
  const input = useRef<HTMLInputElement>(null),
    [file, setFile] = useState<File | null>(null),
    [busy, setBusy] = useState(""),
    [error, setError] = useState(""),
    [window, setWindow] = useState(20);
  const finish = useLatest(onTrained);
  useEffect(() => {
    if (!busyJob || !["queued", "running"].includes(busyJob.status)) return;
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout>;
    const tick = async () => {
      try {
        const next = await request<Job>(
          "/jobs/" + encodeURIComponent(busyJob.id),
        );
        if (cancelled) return;
        setJob(next);
        if (next.status === "succeeded") finish.current();
        if (next.status === busyJob.status) timer = setTimeout(tick, 1500);
      } catch (e) {
        if (!cancelled) {
          setError((e as Error).message);
          timer = setTimeout(tick, 3500);
        }
      }
    };
    timer = setTimeout(tick, 1000);
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [busyJob?.id, busyJob?.status, finish, setJob]);
  async function upload() {
    if (!file) return;
    setBusy("upload");
    setError("");
    try {
      const form = new FormData();
      form.append("file", file);
      const d = await request<Dataset>("/datasets/upload", {
        method: "POST",
        body: form,
      });
      setFile(null);
      if (input.current) input.current.value = "";
      onUpload(d);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy("");
    }
  }
  async function train() {
    setBusy("train");
    setError("");
    try {
      setJob(
        await request<Job>("/models/train", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ dataset_id: ds.id, failure_window: window }),
        }),
      );
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy("");
    }
  }
  const preview = ds.preview ?? [],
    cols = Object.keys(preview[0] ?? {}),
    training = busyJob && ["queued", "running"].includes(busyJob.status);
  return (
    <>
      {error && <ErrorBox message={error} />}
      <div className="column-grid">
        <Panel title="Import dataset" icon={ArrowUpFromLine}>
          <div className="form-body">
            <label className="file-picker">
              <FileText size={23} />
              <span>{file?.name ?? "Choose a CSV or JSON file"}</span>
              <input
                ref={input}
                type="file"
                accept=".csv,.json,application/json,text/csv"
                onChange={(e) => setFile(e.target.files?.[0] ?? null)}
              />
            </label>
            <p>
              Include a unit identifier, cycle or timestamp, and numeric sensor
              readings.
            </p>
            <button
              className="primary"
              disabled={!file || !!busy}
              onClick={upload}
            >
              <ArrowUpFromLine size={15} />
              {busy === "upload" ? "Importing…" : "Import dataset"}
            </button>
          </div>
        </Panel>
        <Panel title="Model training" icon={Boxes}>
          <div className="form-body">
            <label className="field">
              Failure prediction window{" "}
              <span className="input-unit">
                <input
                  type="number"
                  aria-label="Failure prediction window in cycles"
                  value={window}
                  min={1}
                  max={1000}
                  required
                  onChange={(e) => setWindow(Number(e.target.value))}
                />
                cycles
              </span>
            </label>
            <p>Fit and evaluate a versioned model set for {ds.name}.</p>
            <button
              className="secondary"
              disabled={
                !!busy ||
                !!training ||
                !Number.isInteger(window) ||
                window < 1 ||
                window > 1000
              }
              onClick={train}
            >
              <Play size={15} />
              {training ? "Training in progress…" : "Start training"}
            </button>
            {busyJob && (
              <div className="job-status" role="status">
                {busyJob.dataset_id} · {busyJob.status}
                {busyJob.error && " · " + busyJob.error}
              </div>
            )}
          </div>
        </Panel>
      </div>
      <Panel title="Dataset metadata" icon={Database}>
        <div className="form-body">
          <h3>{ds.name}</h3>
          <p>{ds.description}</p>
          <RecordView
            data={{
              rows: ds.rows,
              equipment_units: ds.units,
              sensor_channels: ds.sensors.length,
              model_version: ds.version ?? "Awaiting training",
            }}
          />
        </div>
      </Panel>
      <Panel
        title="Data preview"
        icon={SquareStack}
        extra={<span className="subtle">{number(preview.length)} rows</span>}
      >
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                {cols.map((c) => (
                  <th key={c}>{c}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {preview.map((r, i) => (
                <tr key={i}>
                  {cols.map((c) => (
                    <td key={c}>
                      {typeof r[c] === "number"
                        ? number(r[c], 4)
                        : String(r[c] ?? "—")}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Panel>
      <Panel title="Data quality" icon={ClipboardList}>
        <RecordView data={ds.quality || {}} />
      </Panel>
    </>
  );
}
