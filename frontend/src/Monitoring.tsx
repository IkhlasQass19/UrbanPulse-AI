import { useState } from "react";
import { AudioWaveform, ChartLine, ClipboardList, Wrench } from "lucide-react";
import {
  Anomalies,
  Equipment,
  ForecastHistory,
  ForecastPoint,
  Reading,
  isImputed,
  number,
  percent,
} from "./api";
import { Panel, Select, UnitTable } from "./components";
import { ChartRow, Trace } from "./charts";
import { Heatmap, Mini } from "./Analysis";
export function Signal({
  readings,
  sensor,
  sensors,
  setSensor,
  forecast,
  history,
  range,
  anomalies,
  catalog = {},
  small = false,
}: {
  readings: Reading[];
  sensor: string;
  sensors: string[];
  setSensor: (s: string) => void;
  forecast: ForecastPoint[];
  history: ForecastHistory[];
  range: number;
  anomalies?: Anomalies;
  catalog?: Record<string, { symbol: string; title: string; unit: string }>;
  small?: boolean;
}) {
  const [show, setShow] = useState(true),
    points = forecast.filter((p) => p.sensor === sensor),
    actual = readings.slice(-range),
    flags = new Set(
      anomalies?.timeline.filter((x) => x.collective_alert).map((x) => x.cycle),
    ),
    stores = new Map(history.map((x) => [x.cycle, x]));
  const seen = actual.at(-1);
  const rows: ChartRow[] = actual.map((x) => {
    const h = show ? stores.get(x.cycle) : null;
    return {
      x: x.cycle,
      actual: isImputed(x, sensor) ? undefined : x[sensor],
      imputed:
        isImputed(x, sensor) && typeof x[sensor] === "number"
          ? x[sensor]
          : undefined,
      predicted: h?.predicted,
      interval:
        h && h.lower != null && h.upper != null
          ? [h.lower, h.upper]
          : undefined,
      flag: flags.has(x.cycle),
    };
  });
  if (show && points.length && seen) {
    if (rows.length && !stores.size)
      rows[rows.length - 1].predicted = seen[sensor];
    for (const p of points.filter((p) => p.cycle > seen.cycle))
      rows.push({
        x: p.cycle,
        predicted: p.value,
        interval:
          p.lower != null && p.upper != null ? [p.lower, p.upper] : undefined,
      });
  }
  return (
    <Panel
      title={small ? "Sensor telemetry" : "Sensor history & forecast"}
      icon={AudioWaveform}
      extra={
        sensors.length > 0 && (
          <Select
            label="Sensor channel"
            value={sensor}
            onChange={setSensor}
            options={sensors.map((s) => ({ value: s, label: s }))}
          />
        )
      }
    >
      <div className="signal-caption">
        <strong>
          {number(seen?.[sensor], 2)} <small>{catalog[sensor]?.unit}</small>
        </strong>
        <span>
          {catalog[sensor]?.title ?? (sensor || "Sensor")} ·{" "}
          {isImputed(seen, sensor)
            ? typeof seen?.[sensor] === "number"
              ? "imputed reading"
              : "missing reading"
            : "latest reading"}
        </span>
        {!small && (
          <label>
            <input
              type="checkbox"
              checked={show}
              onChange={(e) => setShow(e.target.checked)}
            />{" "}
            Forecast
          </label>
        )}
      </div>
      <Trace rows={rows} height={small ? 164 : 250} />
    </Panel>
  );
}
export function SensorReadings({
  readings,
  sensor,
  range,
  anomalies,
}: {
  readings: Reading[];
  sensor: string;
  range: number;
  anomalies?: Anomalies;
}) {
  const flags = new Map(anomalies?.timeline.map((p) => [p.cycle, p]));
  const rows = readings.slice(-range).reverse().slice(0, 25);
  return (
    <div className="column-grid">
      {anomalies && <Heatmap data={anomalies} />}
      <Panel title="Historical readings" icon={ClipboardList}>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Cycle</th>
                <th>{sensor}</th>
                <th>Collective flag</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.cycle}>
                  <td>{number(r.cycle)}</td>
                  <td>
                    {number(r[sensor], 4)}{" "}
                    {isImputed(r, sensor) && (
                      <small>
                        {typeof r[sensor] === "number" ? "Imputed" : "Missing"}
                      </small>
                    )}
                  </td>
                  <td>
                    {flags.has(r.cycle)
                      ? flags.get(r.cycle)?.collective_alert
                        ? "Flagged"
                        : "Clear"
                      : "—"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Panel>
    </div>
  );
}
export function Maintenance({
  units,
  unit,
  pick,
  rulInterval,
  failureWindow,
  degradation,
  range,
}: {
  units: Equipment[];
  unit?: Equipment;
  pick: (s: string) => void;
  rulInterval?: number[] | null;
  failureWindow: number;
  degradation?: {
    history: {
      cycle: number;
      rul: number | null;
      lower: number | null;
      upper: number | null;
      benchmark_rul: number | null;
    }[];
    labelled_error_drift: Record<string, unknown> | null;
  };
  range: number;
}) {
  const [filter, setFilter] = useState("All risk levels");
  const [count, setCount] = useState(20);
  const filtered = units.filter(
    (u) => filter === "All risk levels" || u.risk_level === filter,
  );
  return (
    <>
      <div className="kpis three">
        <Mini
          title="Failure probability"
          value={percent(unit?.failure_probability)}
          detail={"Within " + number(failureWindow) + " cycles"}
        />
        <Mini
          title="Remaining useful life"
          value={number(unit?.rul) + " cy"}
          detail={
            rulInterval
              ? "Estimated interval " +
                rulInterval.map((n) => number(n)).join("–") +
                " cycles"
              : "Model estimate"
          }
        />
        <Mini
          title="Predicted failure window"
          value={
            unit && rulInterval
              ? "Cycle " +
                rulInterval.map((x) => number(unit.cycle + x)).join("–")
              : "—"
          }
          detail="Current cycle plus estimated RUL interval"
        />
      </div>
      <Panel title="Degradation trend" icon={ChartLine}>
        <Trace
          rows={(degradation?.history ?? [])
            .filter((p) => p.rul !== null)
            .slice(-range)
            .map((p) => ({
              x: p.cycle,
              actual: p.benchmark_rul ?? undefined,
              predicted: p.rul ?? undefined,
              interval:
                p.lower != null && p.upper != null
                  ? [p.lower, p.upper]
                  : undefined,
            }))}
          actual="Benchmark RUL"
          predicted="Estimated RUL"
        />
        {degradation?.labelled_error_drift && (
          <div className="panel-foot">
            Recent MAE {number(degradation.labelled_error_drift.recent_mae, 2)}{" "}
            cycles · previous window{" "}
            {number(degradation.labelled_error_drift.previous_mae, 2)} cycles
          </div>
        )}
      </Panel>
      <Panel
        title="Maintenance priorities"
        icon={Wrench}
        extra={
          <Select
            label="Filter equipment risk"
            value={filter}
            onChange={(v) => {
              setFilter(v);
              setCount(20);
            }}
            options={[
              "All risk levels",
              "Critical",
              "High",
              "Moderate",
              "Low",
            ].map((s) => ({ value: s, label: s }))}
          />
        }
      >
        <div className="panel-foot top">
          Ranked by estimated failure probability, then shortest remaining life.
          Review flagged units with a maintenance specialist.
        </div>
        <UnitTable units={filtered.slice(0, count)} select={pick} />
        {filtered.length > count && (
          <button className="more" onClick={() => setCount((n) => n + 20)}>
            Show more equipment
          </button>
        )}
      </Panel>
    </>
  );
}
