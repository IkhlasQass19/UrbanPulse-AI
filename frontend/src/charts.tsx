import { useId } from "react";
import { Activity } from "lucide-react";
import {
  Area,
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceLine,
  ReferenceDot,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { number } from "./api";
export const mint = "#69ddbd",
  blue = "#849df5",
  amber = "#f3be73";
export function Empty({ children }: { children: React.ReactNode }) {
  return (
    <div className="empty">
      <Activity size={19} />
      <span>{children}</span>
    </div>
  );
}
export type ChartRow = {
  x: number;
  actual?: number;
  imputed?: number;
  predicted?: number;
  interval?: [number, number];
  second?: number;
  flag?: boolean;
};
export function Trace({
  rows,
  actual = "Measured",
  predicted = "Forecast",
  second = "",
  threshold,
  decimal = 2,
  axis = "Cycle",
  height = 208,
}: {
  rows: ChartRow[];
  actual?: string;
  predicted?: string;
  second?: string;
  threshold?: number;
  decimal?: number;
  axis?: string;
  height?: number;
}) {
  const id = useId().replaceAll(":", "");
  if (!rows.length)
    return <Empty>No readings available for this selection.</Empty>;
  return (
    <div className="trace">
      <div style={{ height }} role="img" aria-label={actual + " by " + axis}>
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart
            data={rows}
            margin={{ left: -13, right: 10, top: 12, bottom: 0 }}
          >
            <defs>
              <linearGradient id={id} x1="0" x2="0" y1="0" y2="1">
                <stop offset="0" stopColor={mint} stopOpacity={0.24} />
                <stop offset="1" stopColor={mint} stopOpacity={0.015} />
              </linearGradient>
            </defs>
            <CartesianGrid
              vertical={false}
              stroke="var(--grid)"
              strokeDasharray="3 5"
            />
            <XAxis
              dataKey="x"
              tick={{ fill: "var(--muted)", fontSize: 10 }}
              axisLine={false}
              tickLine={false}
              minTickGap={24}
              tickMargin={9}
              type="number"
              domain={["dataMin", "dataMax"]}
              allowDecimals={axis !== "Cycle"}
            />
            <YAxis
              domain={["auto", "auto"]}
              width={62}
              tick={{ fill: "var(--muted)", fontSize: 10 }}
              axisLine={false}
              tickLine={false}
              tickFormatter={(v) => number(v, decimal)}
            />
            <Tooltip
              labelFormatter={(v) => axis + " " + number(v, 2)}
              formatter={(v, n) => [
                Array.isArray(v)
                  ? v.map((x) => number(x, decimal)).join(" – ")
                  : number(Number(v), decimal),
                n,
              ]}
              contentStyle={{
                background: "var(--panel)",
                color: "var(--text)",
                border: "1px solid var(--border)",
                borderRadius: 8,
                fontSize: 12,
              }}
              itemStyle={{ color: "var(--text)" }}
            />
            {threshold !== undefined && (
              <ReferenceLine
                y={threshold}
                stroke={amber}
                strokeDasharray="4 4"
              />
            )}
            <Area
              dataKey="interval"
              name="Prediction interval"
              stroke="none"
              fill={blue}
              fillOpacity={0.14}
              isAnimationActive={false}
              legendType="none"
            />
            <Area
              type="linear"
              dataKey="actual"
              name={actual}
              stroke={mint}
              strokeWidth={2}
              fill={`url(#${id})`}
              isAnimationActive={false}
            />
            <Line
              type="linear"
              dataKey="predicted"
              name={predicted}
              dot={false}
              stroke={blue}
              strokeWidth={2}
              strokeDasharray="5 4"
              isAnimationActive={false}
            />
            {rows.some((r) => r.imputed !== undefined) && (
              <Line
                dataKey="imputed"
                name="Imputed"
                stroke="var(--muted)"
                strokeDasharray="2 3"
                dot={{ r: 2, fill: "var(--muted)" }}
                isAnimationActive={false}
              />
            )}
            {second && (
              <Line
                dataKey="second"
                name={second}
                dot={false}
                stroke={amber}
                strokeWidth={1.7}
                isAnimationActive={false}
              />
            )}
            {rows
              .filter((p) => p.flag && p.actual !== undefined)
              .map((p) => (
                <ReferenceDot
                  key={p.x}
                  x={p.x}
                  y={p.actual}
                  r={2.4}
                  fill={amber}
                  stroke="none"
                />
              ))}
          </ComposedChart>
        </ResponsiveContainer>
      </div>
      <div className="chart-footer">
        <span className="legend">
          <i style={{ background: mint }} />
          {actual}
        </span>
        {rows.some((p) => p.predicted !== undefined) && (
          <span className="legend">
            <i style={{ background: blue }} />
            {predicted}
          </span>
        )}
        {second && (
          <span className="legend">
            <i style={{ background: amber }} />
            {second}
          </span>
        )}
        {rows.some((p) => p.interval) && (
          <span className="legend">
            <i style={{ background: blue, opacity: 0.45 }} />
            Interval
          </span>
        )}
        {rows.some((p) => p.flag) && (
          <span className="legend">
            <i style={{ background: amber }} />
            Anomaly
          </span>
        )}
        {rows.some((r) => r.imputed !== undefined) && (
          <span className="legend">
            <i style={{ background: "var(--muted)" }} />
            Imputed
          </span>
        )}
        <span className="chart-axis">{axis}</span>
      </div>
    </div>
  );
}
