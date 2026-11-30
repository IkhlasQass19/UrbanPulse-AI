import { useState } from "react";
import {
  Activity,
  AudioWaveform,
  Boxes,
  BrainCircuit,
  ChartColumn,
  ChartNoAxesCombined,
  ChartSpline,
  GitCompareArrows,
  Layers3,
  Network,
  ScanLine,
  Waves,
} from "lucide-react";
import {
  Anomalies,
  Explain,
  Model,
  Performance,
  human,
  number,
  percent,
} from "./api";
import { Panel, Select } from "./components";
import { Empty, Trace } from "./charts";

function Heatmap({ data }: { data: Anomalies }) {
  const [mode, setMode] = useState("current"),
    matrix = mode === "baseline" ? data.heatmap.baseline : data.heatmap.current;
  const [focus, setFocus] = useState<string>("");
  const cols = data.heatmap.sensors;
  return (
    <Panel
      title="Sensor correlations"
      icon={Network}
      extra={
        <Select
          label="Correlation window"
          value={mode}
          onChange={setMode}
          options={[
            { value: "current", label: "Recent window" },
            { value: "baseline", label: "Healthy reference" },
          ]}
        />
      }
    >
      <div className="heat-scroll">
        <table className="heatmap">
          <thead>
            <tr>
              <th />
              {cols.map((s) => (
                <th key={s} scope="col">
                  {s}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {cols.map((s, i) => (
              <tr key={s}>
                <th scope="row">{s}</th>
                {cols.map((t, j) => {
                  const val = matrix[i]?.[j];
                  const css =
                    typeof val === "number"
                      ? `rgba(${val >= 0 ? "95,215,179" : "132,148,240"},${0.08 + 0.7 * Math.abs(val)})`
                      : "transparent";
                  const tooltip = s + " × " + t + " = " + number(val, 3);
                  return (
                    <td key={t}>
                      <button
                        aria-label={tooltip}
                        title={tooltip}
                        style={{ background: css }}
                        onFocus={() => setFocus(tooltip)}
                        onMouseEnter={() => setFocus(tooltip)}
                        onClick={() => setFocus(tooltip)}
                      />
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="panel-foot heat-caption">
        <span>{focus || "Select a cell to inspect a correlation."}</span>
        <span>
          −1 <i /> +1
        </span>
      </div>
    </Panel>
  );
}
export { Heatmap };
export function Collective({
  data,
  range,
  isDemo,
  openDemo,
}: {
  data?: Anomalies;
  range: number;
  isDemo: boolean;
  openDemo: () => void;
}) {
  if (!data) return <Empty>Collective analysis is unavailable.</Empty>;
  const comparison = data.comparison;
  const methods = (comparison?.methods ?? {}) as Record<
    string,
    Record<string, number | null>
  >;
  const latest = data.timeline.at(-1);
  return (
    <>
      <div className="context-strip">
        <span>
          <Network size={17} />
          {isDemo
            ? "Synthetic joint-sensor replay"
            : "Sensor relationship analysis"}
        </span>
        {!isDemo && <button onClick={openDemo}>Open synthetic demo →</button>}
      </div>
      <div className="kpis three">
        <Mini
          title="Collective score"
          value={number(latest?.collective_score, 2)}
          detail="Threshold-normalized score"
        />
        <Mini
          title="Individual score"
          value={number(latest?.individual_score, 2)}
          detail="Single-sensor baseline"
        />
        <Mini
          title="Latest classification"
          value={latest ? human(latest.kind) : "—"}
          detail={"Cycle " + number(latest?.cycle)}
        />
      </div>
      <Panel
        title="Individual versus collective detection"
        icon={AudioWaveform}
      >
        <Trace
          rows={data.timeline.slice(-range).map((p) => ({
            x: p.cycle,
            actual: p.collective_score,
            second: p.individual_score,
            flag: p.collective_alert,
          }))}
          actual="Collective"
          second="Individual"
          threshold={1}
        />
        <div className="panel-foot">
          Scores above 1 exceed their fitted decision threshold.
        </div>
      </Panel>
      <div className="column-grid">
        <Heatmap data={data} />
        <Panel title="Changing relationships" icon={GitCompareArrows}>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Sensor pair</th>
                  <th>Reference r</th>
                  <th>Recent r</th>
                </tr>
              </thead>
              <tbody>
                {data.pairs.slice(0, 10).map((p) => (
                  <tr key={p.sensor_a + p.sensor_b}>
                    <td>
                      {p.sensor_a} × {p.sensor_b}
                    </td>
                    <td>{number(p.baseline_correlation, 3)}</td>
                    <td>{number(p.recent_correlation, 3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Panel>
      </div>
      <div className="column-grid">
        <Panel title="Detector signals" icon={ScanLine}>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Detector</th>
                  <th>Raw score</th>
                  <th>Threshold</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(data.scores).map(([k, v]) => (
                  <tr key={k}>
                    <td>{human(k)}</td>
                    <td>{number(v, 3)}</td>
                    <td>{number(data.thresholds[k], 3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Panel>
        <Panel title="Reference-window drift" icon={Waves}>
          <RecordView data={data.drift} />
        </Panel>
      </div>
      {comparison && Object.keys(comparison).length > 0 && (
        <Panel title="Synthetic event evaluation" icon={ChartColumn}>
          <div className="panel-foot top">
            {number(
              comparison.positive_observations_inside_single_channel_limits,
            )}{" "}
            of {number(comparison.positive_observations)} injected observations
            remained inside all single-sensor limits. Warning lead is measured
            to the synthetic inspection marker.
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Detector</th>
                  <th>Point recall</th>
                  <th>Event recall</th>
                  <th>False alarm rate</th>
                  <th>Mean lead (cycles)</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(methods).map(([method, m]) => (
                  <tr key={method}>
                    <td>{method}</td>
                    <td>{percent(m.point_recall)}</td>
                    <td>{percent(m.event_recall)}</td>
                    <td>{percent(m.false_alarm_rate)}</td>
                    <td>{number(m.mean_warning_lead_cycles, 1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Panel>
      )}
    </>
  );
}
export function Mini({
  title,
  value,
  detail,
}: {
  title: string;
  value: string;
  detail: string;
}) {
  return (
    <div className="metric mini">
      <span>{title}</span>
      <strong>{value}</strong>
      <small>{detail}</small>
    </div>
  );
}
export function RecordView({ data }: { data: Record<string, unknown> }) {
  function format(v: unknown): React.ReactNode {
    if (v === null || v === undefined) return "—";
    if (typeof v === "number") return number(v, 4);
    if (Array.isArray(v))
      return v.length > 5 ? (
        <details>
          <summary>{number(v.length)} entries</summary>
          <div className="metadata-items">
            {v.map((item, i) => (
              <span key={i}>{format(item)}</span>
            ))}
          </div>
        </details>
      ) : (
        v.map((item, i) => <div key={i}>{format(item)}</div>)
      );
    if (typeof v === "object")
      return <RecordView data={v as Record<string, unknown>} />;
    return String(v);
  }
  return (
    <dl className="metadata">
      {Object.entries(data).map(([k, v]) => (
        <div key={k}>
          <dt>{human(k)}</dt>
          <dd>{format(v)}</dd>
        </div>
      ))}
    </dl>
  );
}
export function Explanations({ data }: { data?: Explain }) {
  if (!data?.local?.length)
    return (
      <Empty>
        SHAP explanations require a fitted failure-risk model with labelled
        training data.
      </Empty>
    );
  const local = data.local.slice(0, 8),
    maxGlobal = Math.max(...data.global.map((s) => s.importance), 1e-10);
  const rest = data.local.slice(8).reduce((s, x) => s + x.contribution, 0);
  const steps = [
    ...local,
    ...(data.local.length > 8
      ? [{ feature: "Other features", value: 0, contribution: rest }]
      : []),
  ];
  let sum = data.base_value;
  const bars = steps.map((p) => {
    const start = sum;
    sum += p.contribution;
    return { ...p, start, end: sum };
  });
  const lo = Math.min(data.base_value, ...bars.map((x) => x.end)),
    hi = Math.max(data.base_value, ...bars.map((x) => x.end)),
    span = hi - lo || 1;
  const features = data.global.slice(0, 8).map((s) => s.feature);
  const samples = data.summary.filter((p) => features.includes(p.feature)),
    amplitude = Math.max(...samples.map((s) => Math.abs(s.contribution)), 1e-9);
  return (
    <>
      <div className="insight">
        <BrainCircuit size={23} />
        <div>
          <strong>Model interpretation</strong>
          <p>{data.insight}</p>
          <small>
            {data.model} · {data.scale} scale
          </small>
        </div>
      </div>
      <div className="column-grid">
        <Panel title="Local SHAP waterfall" icon={Layers3}>
          <div className="panel-foot top">
            Baseline {number(data.base_value, 3)} → Model output{" "}
            {number(data.output_value, 3)}
          </div>
          <div className="bars">
            {bars.map((b) => (
              <div className="bar-line" key={b.feature}>
                <span title={b.feature}>{b.feature}</span>
                <div className="waterfall">
                  <i
                    style={{
                      left:
                        ((Math.min(b.start, b.end) - lo) / span) * 100 + "%",
                      width:
                        Math.max(0.6, (Math.abs(b.contribution) / span) * 100) +
                        "%",
                      background:
                        b.contribution >= 0 ? "var(--amber)" : "var(--mint)",
                    }}
                  />
                </div>
                <em>
                  {b.contribution >= 0 ? "+" : ""}
                  {number(b.contribution, 3)}
                </em>
              </div>
            ))}
          </div>
        </Panel>
        <Panel title="Global feature importance" icon={ChartColumn}>
          <div className="panel-foot top">
            Mean absolute SHAP value across reference samples
          </div>
          <div className="bars">
            {data.global.slice(0, 9).map((x) => (
              <div className="bar-line" key={x.feature}>
                <span title={x.feature}>{x.feature}</span>
                <div>
                  <i
                    style={{ width: (x.importance / maxGlobal) * 100 + "%" }}
                  />
                </div>
                <em>{number(x.importance, 3)}</em>
              </div>
            ))}
          </div>
        </Panel>
      </div>
      <div className="column-grid">
        <Panel title="SHAP summary" icon={Activity}>
          <div className="panel-foot top">
            Dots show individual reference-sample contributions.
          </div>
          <div className="bars">
            {features.map((f) => (
              <div className="bar-line" key={f}>
                <span title={f}>{f}</span>
                <div className="beeswarm">
                  {samples
                    .filter((s) => s.feature === f)
                    .map((s, i) => (
                      <i
                        key={i}
                        title={f + " · " + number(s.contribution, 4)}
                        style={{
                          left: 50 + (48 * s.contribution) / amplitude + "%",
                          top: 3 + (i % 4) * 2,
                          background:
                            s.contribution > 0 ? "var(--amber)" : "var(--mint)",
                        }}
                      />
                    ))}
                </div>
              </div>
            ))}
          </div>
          <div className="panel-foot">
            Decreasing ← contribution → increasing
          </div>
        </Panel>
        <Panel title="Feature interactions" icon={Network}>
          {data.interactions.length ? (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Feature pair</th>
                    <th>Strength</th>
                  </tr>
                </thead>
                <tbody>
                  {data.interactions.slice(0, 8).map((p) => (
                    <tr key={p.first + p.second}>
                      <td>
                        {p.first} × {p.second}
                      </td>
                      <td>{number(p.strength, 4)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <Empty>This model has no interaction estimates.</Empty>
          )}
        </Panel>
      </div>
    </>
  );
}
export function PerformancePage({ data }: { data?: Performance }) {
  const [chosen, setChosen] = useState("forecast"),
    [chosenModel, setModel] = useState(""),
    [split, setSplit] = useState("metrics");
  if (!data?.tasks)
    return <Empty>Train a model to view evaluation results.</Empty>;
  const tasks = Object.keys(data.tasks).filter((k) => data.tasks[k]?.length),
    task = tasks.includes(chosen) ? chosen : tasks[0],
    rows = data.tasks[task] || [];
  const model = rows.find((m) => m.model === chosenModel) ?? rows[0];
  const cols =
    task === "failure"
      ? ["precision", "recall", "f1", "roc_auc", "pr_auc", "brier_score"]
      : ["mae", "rmse", "r2"];
  const labels: Record<string, string> = {
    forecast: "Forecasting",
    rul: "Remaining useful life",
    failure: "Failure risk",
    mae: "MAE",
    rmse: "RMSE",
    r2: "R²",
    roc_auc: "ROC AUC",
    pr_auc: "PR AUC",
    f1: "F1",
    brier_score: "Brier",
  };
  return (
    <>
      <div className="tabs" role="group" aria-label="Evaluation task">
        {tasks.map((t) => (
          <button
            key={t}
            className={task === t ? "active" : ""}
            onClick={() => {
              setChosen(t);
              setModel("");
            }}
          >
            {labels[t] ?? t}
          </button>
        ))}
      </div>
      <Panel
        title="Model leaderboard"
        icon={ChartNoAxesCombined}
        extra={
          <Select
            label="Evaluation split"
            value={split}
            onChange={setSplit}
            options={[
              { value: "metrics", label: "Independent test" },
              { value: "validation_metrics", label: "Validation" },
            ]}
          />
        }
      >
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Model</th>
                {cols.map((k) => (
                  <th key={k}>{labels[k] ?? human(k)}</th>
                ))}
                <th>Train time</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((m) => (
                <tr key={m.model}>
                  <td>
                    <button
                      className="unit-link"
                      onClick={() => setModel(m.model)}
                    >
                      {m.model}
                    </button>
                    {data.selected[task] === m.model && (
                      <small className="selected-model">Selected</small>
                    )}
                  </td>
                  {cols.map((k) => (
                    <td key={k}>
                      {number(
                        (split === "metrics"
                          ? m.metrics
                          : m.validation_metrics)?.[k],
                        3,
                      )}
                    </td>
                  ))}
                  <td>{number(m.train_seconds, 2)} s</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Panel>
      {model && (
        <Panel
          title="Model diagnostics"
          icon={ChartSpline}
          extra={
            <Select
              label="Diagnostic model"
              value={model.model}
              onChange={setModel}
              options={rows.map((m) => ({ value: m.model, label: m.model }))}
            />
          }
        >
          <Diagnostics model={model} split={split} task={task} />
        </Panel>
      )}
      <Panel title="Evaluation splits" icon={Boxes}>
        <RecordView data={data.split || {}} />
      </Panel>
    </>
  );
}
function Diagnostics({
  model,
  split,
  task,
}: {
  model: Model;
  split: string;
  task: string;
}) {
  const m =
    (split === "metrics" ? model.metrics : model.validation_metrics) || {};
  if (task !== "failure")
    return (
      <div className="kpis three inset">
        {["mae", "rmse", "r2"].map((k, i) => (
          <Mini
            key={k}
            title={
              ["Mean absolute error", "Root mean squared error", "R² score"][i]
            }
            value={number(m[k], 4)}
            detail={model.model}
          />
        ))}
      </div>
    );
  const roc = (m.roc_curve || []) as { fpr: number; tpr: number }[],
    pr = (m.pr_curve || []) as { recall: number; precision: number }[],
    matrix = (m.confusion_matrix || []) as number[][];
  return (
    <>
      <div className="column-grid inset">
        <div>
          <h3>ROC curve</h3>
          <Trace
            rows={roc.map((p) => ({ x: p.fpr, actual: p.tpr }))}
            actual="True positive rate"
            axis="False positive rate"
            height={160}
          />
        </div>
        <div>
          <h3>Precision–recall curve</h3>
          <Trace
            rows={pr.map((p) => ({ x: p.recall, actual: p.precision }))}
            actual="Precision"
            axis="Recall"
            height={160}
          />
        </div>
      </div>
      {typeof m.expected_calibration_error === "number" && (
        <div className="panel-foot">
          Expected calibration error {number(m.expected_calibration_error, 4)} ·
          Brier score {number(m.brier_score, 4)} · decision threshold{" "}
          {percent(m.threshold)}
        </div>
      )}
      {matrix.length === 2 && (
        <div className="inset">
          <h3>Confusion matrix</h3>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Actual / predicted</th>
                  <th>No failure</th>
                  <th>Failure</th>
                </tr>
              </thead>
              <tbody>
                {matrix.map((r, i) => (
                  <tr key={i}>
                    <td>{i ? "Failure" : "No failure"}</td>
                    {r.map((v, j) => (
                      <td key={j}>{number(v)}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </>
  );
}
