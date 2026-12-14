import type { Gov, Site } from "./api";
import { FAMILY_COLORS, RAMPS, type RGB, diverge, fmt, sample } from "./theme";

export type LensId = "churn" | "contact" | "experience" | "network";

export type Legend =
  | { kind: "ramp"; stops: string[]; low: string; high: string }
  | { kind: "diverging"; stops: string[]; low: string; mid: string; high: string }
  | { kind: "categories"; items: { label: string; color: string }[] };

export type Lens = {
  id: LensId;
  name: string;
  question: string;
  height: string; // what column height means
  color: string; // what colour means
  elev: (s: Site) => number;
  fill: (s: Site, ctx: Ctx) => RGB;
  govFill: (g: Gov, ctx: Ctx) => RGB;
  govValue: (g: Gov) => number;
  govLabel: (g: Gov) => string;
  legend: Legend;
  task: string; // which result file feeds the lens
};

export type Ctx = { national: { tech: number; com: number; canc: number }; maxGovRate: number };

const rgbHex = (c: RGB) => "#" + c.map((x) => Math.round(x).toString(16).padStart(2, "0")).join("");

export function makeCtx(sites: Site[], govs: Gov[]): Ctx {
  const t = sites.reduce((a, s) => [a[0] + s.contacts_technical, a[1] + s.contacts_commercial, a[2] + s.contacts_cancellation], [0, 0, 0]);
  const n = t[0] + t[1] + t[2] || 1;
  const rates = govs.map((g) => (g.inc_n_30d ?? 0) / Math.max(1, g.sites ?? 1));
  return { national: { tech: t[0] / n, com: t[1] / n, canc: t[2] / n }, maxGovRate: Math.max(...rates, 0.01) };
}

function dominantLift(tech: number, com: number, canc: number, ctx: Ctx): { family: string; lift: number } {
  const n = tech + com + canc;
  if (!n) return { family: "none", lift: 0 };
  const lifts = [
    ["Technical", tech / n / ctx.national.tech],
    ["Commercial", com / n / ctx.national.com],
    ["Cancellation", canc / n / ctx.national.canc],
  ] as [string, number][];
  lifts.sort((a, b) => b[1] - a[1]);
  return { family: lifts[0][0], lift: lifts[0][1] };
}

const famRGB = (f: string): RGB => {
  const h = FAMILY_COLORS[f] ?? "#c4c9ce";
  return [parseInt(h.slice(1, 3), 16), parseInt(h.slice(3, 5), 16), parseInt(h.slice(5, 7), 16)];
};

const fade = (c: RGB, k: number): RGB => [c[0] + (244 - c[0]) * k, c[1] + (244 - c[1]) * k, c[2] + (244 - c[2]) * k];

export const LENSES: Lens[] = [
  {
    id: "churn",
    name: "Churn risk",
    question: "Where are customers about to leave?",
    height: "Expected churners on the site",
    color: "Average churn probability",
    elev: (s) => s.expected_churners,
    fill: (s) => sample(RAMPS.churn, ((s.mean_churn_p ?? 0) - 0.01) / 0.14),
    govFill: (g) => sample(RAMPS.churn, ((g.mean_churn_p ?? 0) - 0.02) / 0.08),
    govValue: (g) => g.expected_churners ?? 0,
    govLabel: (g) => `${fmt.one(g.expected_churners)} expected churners`,
    legend: { kind: "ramp", stops: RAMPS.churn.map(rgbHex), low: "1%", high: "15%+" },
    task: "t1_churn",
  },
  {
    id: "contact",
    name: "Contact reasons",
    question: "Why are customers calling, and where?",
    height: "Contacts since September",
    color: "Reason family that is over-represented on the site",
    elev: (s) => s.contacts_recent,
    fill: (s, ctx) => {
      const d = dominantLift(s.contacts_technical, s.contacts_commercial, s.contacts_cancellation, ctx);
      return d.family === "none" ? [204, 204, 204] : fade(famRGB(d.family), Math.max(0, 0.55 - (d.lift - 1) * 1.2));
    },
    govFill: (g, ctx) => {
      const d = dominantLift(g.contacts_technical ?? 0, g.contacts_commercial ?? 0, g.contacts_cancellation ?? 0, ctx);
      return d.family === "none" ? [204, 204, 204] : fade(famRGB(d.family), Math.max(0.15, 0.6 - (d.lift - 1) * 1.5));
    },
    govValue: (g) => g.contacts_recent ?? 0,
    govLabel: (g) => `${fmt.int(g.contacts_recent)} contacts`,
    legend: { kind: "categories", items: Object.entries(FAMILY_COLORS).map(([label, color]) => ({ label, color })) },
    task: "t2_typology",
  },
  {
    id: "experience",
    name: "Voice experience",
    question: "Where is the call experience worst?",
    height: "Customers in the worst quarter",
    color: "Average voice QoE score (50 is the network average)",
    elev: (s) => s.poor_qoe,
    fill: (s) => (s.qoe_evaluated > 0 ? diverge(s.mean_qoe ?? 50, 50, 8) : RAMPS.qoeMid),
    govFill: (g) => diverge(g.mean_qoe ?? 50, 50.5, 3),
    govValue: (g) => g.poor_qoe ?? 0,
    govLabel: (g) => `${fmt.int(g.poor_qoe)} with poor QoE`,
    legend: {
      kind: "diverging",
      stops: [...RAMPS.qoeBad.slice().reverse(), RAMPS.qoeMid, ...RAMPS.qoeGood].map(rgbHex),
      low: "Worse", mid: "Average", high: "Better",
    },
    task: "t3_qoe",
  },
  {
    id: "network",
    name: "Network incidents",
    question: "Which sites had outages in the last 30 days?",
    height: "Incident minutes, last 30 days",
    color: "Number of incidents, last 30 days",
    elev: (s) => Math.sqrt(s.inc_minutes_30d || 0),
    fill: (s) => (s.inc_n_30d ? sample(RAMPS.incidents, (s.inc_n_30d - 1) / 5) : [214, 214, 214]),
    govFill: (g, ctx) => sample(RAMPS.incidents, ((g.inc_n_30d ?? 0) / Math.max(1, g.sites ?? 1)) / ctx.maxGovRate),
    govValue: (g) => g.inc_n_30d ?? 0,
    govLabel: (g) => `${fmt.int(g.inc_n_30d)} incidents`,
    legend: { kind: "ramp", stops: RAMPS.incidents.map(rgbHex), low: "1", high: "6+" },
    task: "base",
  },
];

export const lensById = (id: LensId) => LENSES.find((l) => l.id === id)!;
