import { useEffect, useMemo, useRef, useState } from "react";
import {
  Pause,
  Play,
  ArrowDownToLine,
  AudioWaveform,
  Bell,
  Boxes,
  BrainCircuit,
  ChartNoAxesCombined,
  ChevronRight,
  Database,
  Gauge,
  Grid2X2,
  HeartPulse,
  Layers3,
  Menu,
  Moon,
  Network,
  Radar,
  RadioTower,
  ScanLine,
  SlidersHorizontal,
  Sun,
  Wrench,
  X,
  type LucideIcon,
} from "lucide-react";
import {
  Anomalies,
  Dataset,
  Equipment,
  Explain,
  Fleet,
  ForecastHistory,
  ForecastPoint,
  Job,
  Notice,
  Performance,
  Reading,
  mean,
  isImputed,
  number,
  path,
  percent,
  request,
  useResource,
} from "./api";
import {
  Alerts,
  Badge,
  ButtonLink,
  ErrorBox,
  Panel,
  Select,
  UnitTable,
} from "./components";
import { Collective, Explanations, PerformancePage } from "./Analysis";
import { Maintenance, SensorReadings, Signal } from "./Monitoring";
import { DataPage } from "./Data";
import { DigitalTwin } from "./DigitalTwin";
import { Empty, Trace } from "./charts";

const nav = [
  {
    id: "overview",
    label: "Fleet overview",
    group: "Operations",
    icon: Grid2X2,
    sub: "Operational health and early warnings across your equipment fleet.",
  },
  {
    id: "sensors",
    label: "Sensor monitoring",
    group: "Operations",
    icon: AudioWaveform,
    sub: "Explore measured sensor signals, anomaly markers, and forecasts.",
  },
  {
    id: "maintenance",
    label: "Predictive maintenance",
    group: "Operations",
    icon: Wrench,
    sub: "Prioritize equipment using estimated failure risk and remaining useful life.",
  },
  {
    id: "collective",
    label: "Collective anomalies",
    group: "Intelligence",
    icon: Network,
    sub: "Inspect changing relationships between sensors in the selected unit.",
  },
  {
    id: "explain",
    label: "Explainable AI",
    group: "Intelligence",
    icon: BrainCircuit,
    sub: "Inspect the sensor features associated with the model’s failure-risk estimate.",
  },
  {
    id: "performance",
    label: "Model performance",
    group: "Intelligence",
    icon: ChartNoAxesCombined,
    sub: "Compare fitted models on validation and independent test data.",
  },
  {
    id: "data",
    label: "Data management",
    group: "Workspace",
    icon: Database,
    sub: "Import sensor data, review quality reports, and train model versions.",
  },
];
const route = () =>
  nav.some((n) => n.id === location.hash.slice(1))
    ? location.hash.slice(1)
    : "overview";
function readLocal(k: string) {
  try {
    return localStorage.getItem(k);
  } catch {
    return null;
  }
}
function Kpi({
  icon: Icon,
  label,
  value,
  unit,
  note,
  color,
}: {
  icon: LucideIcon;
  label: string;
  value: string;
  unit?: string;
  note: string;
  color: string;
}) {
  return (
    <div className={"metric " + color}>
      <div className="metric-label">
        <span>{label}</span>
        <Icon size={16} />
      </div>
      <div className="metric-value">
        {value}
        <small>{unit}</small>
      </div>
      <div className="metric-note">
        <span />
        {note}
      </div>
    </div>
  );
}
function WhatIf({
  sensors,
  readings,
  ds,
  unit,
}: {
  sensors: string[];
  readings: Reading[];
  ds: string;
  unit: Equipment;
}) {
  const [s, setS] = useState(sensors[0] ?? ""),
    [v, setV] = useState(""),
    [result, setResult] = useState<{
      failure_probability: number | null;
      risk_level: string | null;
    } | null>(null),
    [error, setError] = useState(""),
    [busy, setBusy] = useState(false);
  async function run() {
    if (!s || !v || !Number.isFinite(Number(v))) return;
    setError("");
    setBusy(true);
    try {
      const out = await request<{
        failure_probability: number | null;
        risk_level: string | null;
      }>("/predict/failure", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          dataset_id: ds,
          unit_id: unit.id,
          overrides: { [s]: Number(v) },
        }),
      });
      setResult(out);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }
  return (
    <Panel title="What-if sensor analysis" icon={SlidersHorizontal}>
      <div className="form-body">
        <p>Change one latest reading to recalculate risk for this scenario.</p>
        <div className="inline-controls">
          <Select
            label="Scenario sensor"
            value={s}
            onChange={(x) => {
              setS(x);
              setV("");
              setResult(null);
            }}
            options={sensors.map((s) => ({ value: s, label: s }))}
          />
          <input
            aria-label="Hypothetical sensor reading"
            type="number"
            step="any"
            value={v}
            placeholder={"Current " + number(readings.at(-1)?.[s], 3)}
            onChange={(e) => {
              setV(e.target.value);
              setResult(null);
            }}
          />
          <button className="secondary" disabled={!v || busy} onClick={run}>
            {busy ? "Calculating…" : "Calculate risk"}
          </button>
        </div>
        {error && <ErrorBox message={error} />}{" "}
        {result && (
          <p role="status">
            Original estimate {percent(unit.failure_probability)} → scenario
            estimate <strong>{percent(result.failure_probability)}</strong> ·{" "}
            {result.risk_level ?? "Unscored"}
          </p>
        )}
      </div>
    </Panel>
  );
}
export default function App() {
  const [page, setPage] = useState(route),
    [dataset, setDataset] = useState("fd001"),
    [chosen, setChosen] = useState(""),
    [channel, setChannel] = useState(""),
    [revision, setRev] = useState(0),
    [range, setRange] = useState(100),
    [mobile, setMobile] = useState(false),
    [light, setLight] = useState(readLocal("urbanpulse-theme") === "light"),
    [alertsOpen, setAlertsOpen] = useState(false),
    [error, setError] = useState(""),
    [job, setJob] = useState<Job | null>(null),
    [threshold, setThreshold] = useState(1),
    [from, setFrom] = useState(""),
    [to, setTo] = useState(""),
    [until, setUntil] = useState(""),
    [alertHistory, setHistory] = useState(false);
  const dialog = useRef<HTMLDialogElement>(null);
  const [playing, setPlaying] = useState(false);
  const current = nav.find((n) => n.id === page)!;
  const go = (v: string) => {
    location.hash = v;
    setMobile(false);
    setAlertsOpen(false);
    if (v === page) window.scrollTo(0, 0);
  };
  const refresh = () => setRev((n) => n + 1);
  const changeDs = (d: string) => {
    setPlaying(false);
    setDataset(d);
    setChosen("");
    setChannel("");
    setError("");
    setFrom("");
    setTo("");
    setUntil("");
  };
  useEffect(() => {
    const handle = () => {
      setPage(route());
      setMobile(false);
      window.scrollTo(0, 0);
    };
    window.addEventListener("hashchange", handle);
    return () => window.removeEventListener("hashchange", handle);
  }, []);
  useEffect(() => {
    document.title = current.label + " · UrbanPulse AI";
  }, [current]);
  useEffect(() => {
    document.documentElement.dataset.theme = light ? "light" : "dark";
    try {
      localStorage.setItem("urbanpulse-theme", light ? "light" : "dark");
    } catch {}
  }, [light]);
  useEffect(() => {
    if (alertsOpen) dialog.current?.showModal();
    else if (dialog.current?.open) dialog.current.close();
  }, [alertsOpen]);
  useEffect(() => {
    if (!mobile) return;
    const handler = (e: KeyboardEvent) => {
      if (e.key === "Escape") setMobile(false);
    };
    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  }, [mobile]);
  const allDatasets = useResource<{ datasets: Dataset[] }>(
    "/datasets",
    revision,
  );
  const ds = allDatasets.data?.datasets.find((d) => d.id === dataset);
  const fleet = useResource<Fleet>(
    ds ? path("/equipment", dataset) : null,
    revision,
  );
  const notices = useResource<{ alerts: Notice[]; total: number }>(
    ds
      ? path(
          "/alerts" +
            (alertsOpen && alertHistory ? "?include_history=true" : ""),
          dataset,
        )
      : null,
    revision,
  );
  const units = fleet.data?.equipment ?? [];
  const sorted = useMemo(
    () =>
      [...units].sort(
        (a, b) =>
          (b.failure_probability ?? -1) - (a.failure_probability ?? -1) ||
          (a.rul ?? Infinity) - (b.rul ?? Infinity) ||
          a.id.localeCompare(b.id),
      ),
    [fleet.data],
  );
  const unit = units.find((u) => u.id === chosen) ?? sorted[0],
    uid = unit?.id ?? "";
  const pick = (id: string) => {
    setPlaying(false);
    setChosen(id);
    setFrom("");
    setTo("");
    setUntil("");
  };
  const sensors = ds?.sensors ?? [],
    sensor = sensors.includes(channel)
      ? channel
      : (sensors.find((x) => /^sensor_?11$/i.test(x)) ?? sensors[0] ?? "");
  const monitor = page === "sensors",
    isOverview = page === "overview",
    maintenance = page === "maintenance",
    collective = page === "collective",
    explain = page === "explain",
    hasModel = !!ds?.trained && !!uid;
  useEffect(() => {
    if (!playing || !monitor || !unit) return;
    const current = Number(until);
    if (current >= unit.cycle) {
      setPlaying(false);
      return;
    }
    const timer = window.setTimeout(() => setUntil(String(current + 1)), 1800);
    return () => window.clearTimeout(timer);
  }, [playing, monitor, unit, until]);
  useEffect(() => {
    if (!monitor) setPlaying(false);
  }, [monitor]);
  const body = {
    dataset_id: dataset,
    unit_id: uid,
    ...(monitor && until ? { end_cycle: Number(until) } : {}),
  };
  const unitPath = "/equipment/" + encodeURIComponent(uid);
  const reading = useResource<{
    readings: Reading[];
    forecast_history: ForecastHistory[];
    catalog?: Record<string, { symbol: string; title: string; unit: string }>;
  }>(
    uid && (isOverview || monitor || explain)
      ? path(
          unitPath +
            "/sensors?limit=" +
            (monitor ? "4000" : String(range)) +
            (sensor ? "&sensor=" + encodeURIComponent(sensor) : "") +
            (monitor && until ? "&end_cycle=" + encodeURIComponent(until) : ""),
          dataset,
        )
      : null,
    revision,
  );
  const forecast = useResource<{ forecast: ForecastPoint[] }>(
    hasModel && (isOverview || monitor) ? "/predict/forecast" : null,
    revision,
    body,
  );
  const anomalies = useResource<Anomalies>(
    hasModel && (collective || monitor) ? "/detect/collective-anomalies" : null,
    revision,
    { ...body, threshold_multiplier: collective ? threshold : 1 },
  );
  const rul = useResource<{ rul_interval: number[] | null }>(
    hasModel && maintenance ? "/predict/rul" : null,
    revision,
    body,
  );
  const degradation = useResource<{
    history: {
      cycle: number;
      rul: number | null;
      lower: number | null;
      upper: number | null;
      benchmark_rul: number | null;
    }[];
    labelled_error_drift: Record<string, unknown> | null;
  }>(
    hasModel && maintenance ? path(unitPath + "/degradation", dataset) : null,
    revision,
  );
  const explanation = useResource<Explain>(
    hasModel && explain ? "/explain/prediction" : null,
    revision,
    body,
  );
  const performance = useResource<Performance>(
    ds?.trained && page === "performance"
      ? path("/models/performance", dataset)
      : null,
    revision,
  );
  const pickMaint = (id: string) => {
    pick(id);
    go("maintenance");
  };
  const active = notices.data?.alerts ?? [];
  const readingRows = reading.data?.readings ?? [];
  const filtered = monitor
    ? readingRows.filter((r) => {
        const date = String(r.timestamp ?? "").slice(0, 10);
        return (!from || date >= from) && (!to || date <= to);
      })
    : readingRows;
  const online = !!allDatasets.data,
    ready = !!fleet.data,
    health = mean(units.map((u) => u.health)),
    rulMean = mean(units.map((u) => u.rul)),
    high = units.filter((u) =>
      /high|critical/i.test(u.risk_level ?? ""),
    ).length,
    scored = units.some((u) => u.failure_probability != null),
    anomalyCount = units.filter((u) => u.anomaly).length,
    liveThreshold = fleet.data?.decision_threshold ?? 0.5,
    flagged = units.filter(
      (u) =>
        u.failure_probability != null && u.failure_probability >= liveThreshold,
    ).length,
    fWindow = fleet.data?.failure_window ?? 20;
  const errors = [
    allDatasets.error,
    fleet.error,
    notices.error,
    reading.error,
    forecast.error,
    anomalies.error,
    rul.error,
    degradation.error,
    performance.error,
    error,
  ].filter((s): s is string => !!s);
  const source = ds?.kind ?? "";
  const benchmark = dataset === "fd001",
    datasetCaption = benchmark
      ? "NASA C-MAPSS / FD001"
      : (ds?.name ?? "Loading dataset");
  const selectUnit = (
    <Select
      label="Equipment unit"
      value={uid}
      onChange={pick}
      options={units.map((u) => ({ value: u.id, label: u.id }))}
    />
  );
  const selectRange = (
    <Select
      label="Cycle range"
      value={String(range)}
      onChange={(s) => setRange(Number(s))}
      options={[25, 50, 100, 300, 1000].map((n) => ({
        value: String(n),
        label: "Last " + n + " cycles",
      }))}
    />
  );
  async function ack(a: Notice) {
    try {
      await request(path("/alerts/" + encodeURIComponent(a.id), dataset), {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ acknowledged: true }),
      });
      refresh();
    } catch (e) {
      setError((e as Error).message);
    }
  }
  const viewAlerts = () => {
    setHistory(false);
    setAlertsOpen(true);
  };
  const tools = (
    <div className="heading-actions">
      {isOverview || maintenance ? (
        <a
          className={"primary " + (!hasModel ? "disabled" : "")}
          aria-disabled={!hasModel}
          href={
            hasModel
              ? "/api" + path("/report/" + encodeURIComponent(uid), dataset)
              : undefined
          }
          download
        >
          <ArrowDownToLine size={16} />
          Export report
        </a>
      ) : null}
    </div>
  );
  return (
    <div className="app">
      {mobile && (
        <button
          className="scrim"
          aria-label="Close navigation"
          onClick={() => setMobile(false)}
        />
      )}
      <aside className={mobile ? "sidebar open" : "sidebar"}>
        <a className="brand" href="#overview" onClick={() => setMobile(false)}>
          <img src="/pulse.svg" width="33" height="33" alt="" />
          <span>
            UrbanPulse<span className="brand-ai">AI</span>
          </span>
        </a>
        <button
          className="mobile-close icon-button"
          aria-label="Close navigation"
          onClick={() => setMobile(false)}
        >
          <X size={18} />
        </button>
        <nav>
          {["Operations", "Intelligence", "Workspace"].map((group) => (
            <div key={group} className="nav-group">
              <p>{group}</p>
              {nav
                .filter((n) => n.group === group)
                .map(({ id, label, icon: Icon }) => (
                  <a
                    key={id}
                    href={"#" + id}
                    onClick={() => setMobile(false)}
                    aria-current={page === id ? "page" : undefined}
                    className={page === id ? "active" : ""}
                  >
                    <Icon size={17} strokeWidth={1.7} />
                    {label}
                    {page === id && <i />}
                  </a>
                ))}
            </div>
          ))}
        </nav>
        <div className="sidebar-bottom">
          <div className="sys-block">
            <span className={"status-dot " + (online ? "green" : "amber")} />
            <div>
              <strong>
                {online
                  ? "API connected"
                  : allDatasets.error
                    ? "API unavailable"
                    : "Connecting…"}
              </strong>
              <small>Inference service</small>
            </div>
            <RadioTower size={16} />
          </div>
          <div className="side-foot">
            <Layers3 size={14} /> UrbanPulse workspace
          </div>
        </div>
      </aside>
      <div className="workspace">
        <header className="topbar">
          <button
            className="menu icon-button"
            aria-label="Open navigation"
            onClick={() => setMobile(true)}
          >
            <Menu size={19} />
          </button>
          <div className="breadcrumb">
            <Layers3 size={15} />
            <span>Workspace</span>
            <ChevronRight size={12} />
            <strong>{current.label}</strong>
          </div>
          <div className="top-actions">
            <span className="source-select">
              <Database size={13} />
              <Select
                label="Active dataset"
                value={ds?.id ?? ""}
                onChange={changeDs}
                options={(allDatasets.data?.datasets ?? []).map((d) => ({
                  value: d.id,
                  label: d.id === "fd001" ? "NASA C-MAPSS FD001" : d.name,
                }))}
              />
            </span>
            <span className="bar-divider" />
            <button
              className="icon-button"
              aria-label={
                light ? "Switch to dark theme" : "Switch to light theme"
              }
              onClick={() => setLight((v) => !v)}
            >
              {light ? <Moon size={17} /> : <Sun size={17} />}
            </button>
            <button
              className="icon-button bell"
              aria-label="Open alert inbox"
              onClick={viewAlerts}
            >
              <Bell size={17} />
              {active.some((a) => !a.acknowledged) && <i />}
            </button>
          </div>
        </header>
        <main>
          <div className="page-head">
            <div>
              <div className="eyebrow">
                <i />
                {current.group} console
              </div>
              <h1>{current.label}</h1>
              <p>{current.sub}</p>
            </div>
            {tools}
          </div>
          {errors.map((error, i) => (
            <ErrorBox
              key={i}
              message={error}
              retry={() => {
                setError("");
                refresh();
              }}
            />
          ))}
          {ds && !ds.trained && page !== "data" && (
            <div className="context-strip">
              <span>Model training is required for predictions.</span>
              <button onClick={() => go("data")}>Open data management →</button>
            </div>
          )}
          {!isOverview && page !== "data" && page !== "performance" && unit && (
            <div className="selection-row">
              <div>
                <Boxes size={15} />
                <span>Equipment</span>
                {selectUnit}
              </div>
              {(monitor || maintenance || collective) && selectRange}
              {collective && (
                <Select
                  label="Anomaly threshold multiplier"
                  value={String(threshold)}
                  onChange={(v) => setThreshold(Number(v))}
                  options={[0.75, 1, 1.25, 1.5, 2].map((x) => ({
                    value: String(x),
                    label: "Threshold × " + x,
                  }))}
                />
              )}
            </div>
          )}
          {isOverview && (
            <>
              <div className="kpis">
                <Kpi
                  icon={Boxes}
                  label="Monitored equipment"
                  value={ready ? number(units.length) : "—"}
                  note={benchmark ? "Turbofan engines" : "Equipment units"}
                  color="mint"
                />
                <Kpi
                  icon={HeartPulse}
                  label="Fleet health"
                  value={number(health, 1)}
                  unit={health != null ? "/ 100" : ""}
                  note="Mean model health score"
                  color="blue"
                />
                <Kpi
                  icon={Radar}
                  label="Active anomalies"
                  value={
                    units.some((u) => u.anomaly !== null)
                      ? number(anomalyCount)
                      : "—"
                  }
                  note="Units flagged at latest cycle"
                  color="amber"
                />
                <Kpi
                  icon={Gauge}
                  label="Mean remaining life"
                  value={number(rulMean, 1)}
                  unit={rulMean != null ? "cycles" : ""}
                  note="Estimated across fleet"
                  color="violet"
                />
              </div>
              <div className="overview-grid">
                <Panel
                  title="Equipment explorer"
                  icon={ScanLine}
                  className="engine-panel"
                  extra={
                    <span className="source-tag">
                      <i />
                      {benchmark
                        ? "Benchmark replay"
                        : dataset === "demo"
                          ? "Synthetic replay"
                          : "Dataset replay"}
                    </span>
                  }
                >
                  <div className="engine-head">
                    <div>
                      <div className="eyebrow small">
                        {benchmark
                          ? "Turbofan engine"
                          : (ds?.kind ?? "Equipment")}
                      </div>
                      <h3>{uid || "Loading equipment"}</h3>
                    </div>
                    {units.length > 0 && selectUnit}
                  </div>
                  {benchmark ? (
                    <DigitalTwin />
                  ) : (
                    <div className="replay-trace">
                      <Trace
                        rows={readingRows
                          .slice(-range)
                          .map((r) => ({
                            x: r.cycle,
                            actual: isImputed(r, sensor)
                              ? undefined
                              : r[sensor],
                            imputed:
                              isImputed(r, sensor) &&
                              typeof r[sensor] === "number"
                                ? r[sensor]
                                : undefined,
                          }))}
                        actual={sensor}
                        height={160}
                      />
                    </div>
                  )}
                  <div className="twin-data">
                    <div>
                      <span>Operating cycle</span>
                      <strong>{number(unit?.cycle)}</strong>
                    </div>
                    <div title="100 × (1 − predicted failure probability)">
                      <span>Health score</span>
                      <strong>
                        {number(unit?.health, 1)}
                        <small> / 100</small>
                      </strong>
                    </div>
                    <div>
                      <span>Failure risk</span>
                      <Badge value={unit?.risk_level} />
                    </div>
                  </div>
                </Panel>
                <Panel
                  title="Recent alerts"
                  icon={Bell}
                  className="recent"
                  extra={
                    <span className="count">{number(notices.data?.total)}</span>
                  }
                >
                  {notices.data ? (
                    <Alerts alerts={active.slice(0, 3)} select={pickMaint} />
                  ) : (
                    <Empty>Loading alerts…</Empty>
                  )}
                  <div className="panel-foot">
                    <ButtonLink onClick={viewAlerts}>
                      View alert inbox
                    </ButtonLink>
                  </div>
                </Panel>
              </div>
              <div className="overview-grid lower">
                <Signal
                  readings={readingRows}
                  sensor={sensor}
                  sensors={sensors}
                  setSensor={setChannel}
                  forecast={forecast.data?.forecast ?? []}
                  history={reading.data?.forecast_history ?? []}
                  catalog={reading.data?.catalog}
                  range={range}
                  small
                />
                <Panel
                  title="Maintenance queue"
                  icon={Wrench}
                  extra={
                    <ButtonLink onClick={() => go("maintenance")}>
                      Inspect
                    </ButtonLink>
                  }
                >
                  <div className="risk-summary">
                    <strong>{scored ? number(high) : "—"}</strong> high-risk
                    units <i />{" "}
                    <strong>{scored ? number(flagged) : "—"}</strong> predicted
                    failures
                  </div>
                  <UnitTable
                    units={sorted.slice(0, 4)}
                    select={pickMaint}
                    short
                  />
                  <div
                    className="panel-foot text-small"
                    title="Count at the classifier decision threshold"
                  >
                    Failure window {number(fWindow)} cycles · threshold{" "}
                    {percent(liveThreshold)}
                  </div>
                </Panel>
              </div>
            </>
          )}
          {monitor && (
            <>
              {unit && (
                <div className="cycle-filter">
                  <label>
                    Through cycle{" "}
                    <input
                      type="number"
                      aria-label="Through cycle"
                      min={0}
                      max={unit?.cycle}
                      placeholder={String(unit?.cycle ?? "")}
                      value={until}
                      onChange={(e) =>
                        setUntil(e.target.value.replace(/[^0-9]/g, ""))
                      }
                    />
                  </label>
                  {
                    <button
                      className="minor-btn"
                      onClick={() => {
                        if (
                          !playing &&
                          (!until || Number(until) >= unit.cycle)
                        ) {
                          setUntil(String(Math.max(1, unit.cycle - 24)));
                        }
                        setPlaying(!playing);
                      }}
                    >
                      {playing ? <Pause size={12} /> : <Play size={12} />}{" "}
                      {playing ? "Pause replay" : "Replay cycles"}
                    </button>
                  }
                  {(readingRows[0]?.timestamp || from || to) && (
                    <>
                      <label>
                        From{" "}
                        <input
                          type="date"
                          value={from}
                          onChange={(e) => setFrom(e.target.value)}
                        />
                      </label>
                      <label>
                        To{" "}
                        <input
                          type="date"
                          value={to}
                          onChange={(e) => setTo(e.target.value)}
                        />
                      </label>
                    </>
                  )}
                </div>
              )}
              <Signal
                readings={filtered}
                sensor={sensor}
                sensors={sensors}
                setSensor={setChannel}
                forecast={
                  filtered.at(-1)?.cycle === readingRows.at(-1)?.cycle
                    ? (forecast.data?.forecast ?? [])
                    : []
                }
                history={reading.data?.forecast_history ?? []}
                catalog={reading.data?.catalog}
                range={range}
                anomalies={anomalies.data}
              />
              <SensorReadings
                readings={filtered}
                sensor={sensor}
                range={range}
                anomalies={anomalies.data}
              />
            </>
          )}
          {maintenance && (
            <Maintenance
              units={sorted}
              unit={unit}
              pick={pick}
              rulInterval={rul.data?.rul_interval}
              failureWindow={fWindow}
              range={range}
              degradation={degradation.data}
            />
          )}
          {collective && (
            <Collective
              data={anomalies.data}
              range={range}
              isDemo={dataset === "demo"}
              openDemo={() => changeDs("demo")}
            />
          )}
          {explain && (
            <>
              {explanation.error ? (
                <ErrorBox message={explanation.error} />
              ) : (
                <Explanations data={explanation.data} />
              )}{" "}
              {hasModel && unit && scored && (
                <WhatIf
                  key={dataset + uid}
                  sensors={sensors}
                  readings={readingRows}
                  unit={unit}
                  ds={dataset}
                />
              )}
            </>
          )}
          {page === "performance" && (
            <PerformancePage data={performance.data} />
          )}
          {page === "data" && ds && (
            <DataPage
              ds={ds}
              busyJob={job}
              setJob={setJob}
              onUpload={(d) => {
                changeDs(d.id);
                refresh();
              }}
              onTrained={refresh}
            />
          )}
          <footer className="main-footer">
            <span>
              <i className={"status-dot " + (online ? "green" : "amber")} />
              {datasetCaption}
            </span>
            <span>
              {benchmark
                ? "Industrial simulation benchmark"
                : dataset === "demo"
                  ? "Synthetic demonstration"
                  : source}
            </span>
          </footer>
        </main>
      </div>
      <dialog
        ref={dialog}
        onCancel={() => setAlertsOpen(false)}
        onClose={() => setAlertsOpen(false)}
        className="inbox"
      >
        <div className="panel-head">
          <h2>
            <Bell size={17} />
            Alert inbox
          </h2>
          <button
            autoFocus
            className="icon-button"
            aria-label="Close alert inbox"
            onClick={() => setAlertsOpen(false)}
          >
            <X size={17} />
          </button>
        </div>
        <div className="inbox-filters">
          <label>
            <input
              type="checkbox"
              checked={alertHistory}
              onChange={(e) => setHistory(e.target.checked)}
            />{" "}
            Include earlier model versions
          </label>
          <span>{number(notices.data?.total)} alerts</span>
        </div>
        <Alerts alerts={active} select={pickMaint} all ack={ack} />
      </dialog>
    </div>
  );
}
