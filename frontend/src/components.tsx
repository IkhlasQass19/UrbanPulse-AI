import {
  ChevronDown,
  ChevronRight,
  CircleAlert,
  type LucideIcon,
} from "lucide-react";
import { Equipment, Notice, human, number, percent } from "./api";
import { Empty } from "./charts";
export function Panel({
  icon: Icon,
  title,
  extra,
  children,
  className = "",
}: {
  icon?: LucideIcon;
  title: string;
  extra?: React.ReactNode;
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <section className={"panel " + className}>
      <div className="panel-head">
        <h2>
          {Icon && <Icon size={17} strokeWidth={1.8} />} {title}
        </h2>
        {extra}
      </div>
      {children}
    </section>
  );
}
export function Select({
  label,
  value,
  onChange,
  options,
}: {
  label: string;
  value: string;
  onChange: (s: string) => void;
  options: { value: string; label: string }[];
}) {
  return (
    <label className="select">
      <span className="sr-only">{label}</span>
      <select
        aria-label={label}
        value={value}
        onChange={(e) => onChange(e.target.value)}
      >
        {options.map((o) => (
          <option key={o.value} value={o.value}>
            {o.label}
          </option>
        ))}
      </select>
      <ChevronDown size={13} />
    </label>
  );
}
export function Badge({ value }: { value?: string | null }) {
  const color = /critical|high|severe/i.test(value || "")
    ? "danger"
    : /medium|moderate|warn|elevated/i.test(value || "")
      ? "warn"
      : value
        ? "good"
        : "quiet";
  return (
    <span className={"badge " + color}>
      <i />
      {value ?? "Unscored"}
    </span>
  );
}
export function ButtonLink({
  children,
  onClick,
}: {
  children: React.ReactNode;
  onClick: () => void;
}) {
  return (
    <button className="link-button" onClick={onClick}>
      {children}
      <ChevronRight size={14} />
    </button>
  );
}
export function ErrorBox({
  message,
  retry,
}: {
  message: string;
  retry?: () => void;
}) {
  return (
    <div className="error-box" role="alert">
      <CircleAlert size={16} />
      <span>{message}</span>
      {retry && <button onClick={retry}>Retry</button>}
    </div>
  );
}
export function Alerts({
  alerts,
  select,
  all = false,
  ack,
}: {
  alerts: Notice[];
  select: (u: string) => void;
  all?: boolean;
  ack?: (a: Notice) => void;
}) {
  return alerts.length ? (
    <div className="alert-list">
      {alerts.map((a) => (
        <div className="alert-row" key={a.id}>
          <i
            className={
              "status-dot " +
              (/critical|high/i.test(a.severity) ? "red" : "amber")
            }
          />
          <div>
            <button className="alert-title" onClick={() => select(a.unit_id)}>
              {human(a.kind)}
            </button>
            <p>{a.message}</p>
            <small>
              {a.unit_id}
              <span>·</span>Cycle {number(a.cycle)}
            </small>
          </div>
          {all && ack && (
            <button
              className="minor-btn"
              disabled={a.acknowledged}
              onClick={() => ack(a)}
            >
              {a.acknowledged ? "Acknowledged" : "Acknowledge"}
            </button>
          )}
        </div>
      ))}
    </div>
  ) : (
    <Empty>No alerts in this dataset.</Empty>
  );
}
export function UnitTable({
  units,
  select,
  short = false,
}: {
  units: Equipment[];
  select: (s: string) => void;
  short?: boolean;
}) {
  if (!units.length) return <Empty>No equipment matches this selection.</Empty>;
  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Equipment</th>
            <th>Risk</th>
            {!short && <th>Probability</th>}
            <th>RUL</th>
            {!short && <th>Health</th>}
          </tr>
        </thead>
        <tbody>
          {units.map((u) => (
            <tr key={u.id}>
              <td>
                <button className="unit-link" onClick={() => select(u.id)}>
                  {u.id} <ChevronRight size={12} />
                </button>
              </td>
              <td>
                <Badge value={u.risk_level} />
              </td>
              {!short && <td>{percent(u.failure_probability)}</td>}
              <td>
                {number(u.rul)} <small>cy</small>
              </td>
              {!short && <td>{number(u.health)}</td>}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
