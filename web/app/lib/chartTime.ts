// Time on chart axes. Payload timestamps are ISO strings without a zone
// ("2024-01-01T00:00:00"); every chart reads them as UTC, for the axis and the labels
// alike, so no viewer's local zone can shift a month or a day.

const HAS_ZONE = /(Z|[+-]\d{2}:?\d{2})$/;

function parseSlow(iso: string): number {
  const s = iso.length === 10 ? `${iso}T00:00:00` : iso;
  return Date.parse(HAS_ZONE.test(s) ? s : `${s}Z`) / 1000;
}

const DIGIT = (c: number) => c >= 48 && c <= 57;
const d2 = (s: string, i: number) => (s.charCodeAt(i) - 48) * 10 + (s.charCodeAt(i + 1) - 48);
const MONTH_DAYS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
const isLeap = (y: number) => (y % 4 === 0 && y % 100 !== 0) || y % 400 === 0;

/** Days since 1970-01-01 of a proleptic Gregorian date (H. Hinnant's days_from_civil). */
function daysFromCivil(y: number, m: number, d: number): number {
  y -= m <= 2 ? 1 : 0;
  const era = Math.floor(y / 400);
  const yoe = y - era * 400;
  const doy = Math.floor((153 * (m + (m > 2 ? -3 : 9)) + 2) / 5) + d - 1;
  const doe = yoe * 365 + Math.floor(yoe / 4) - Math.floor(yoe / 100) + doy;
  return era * 146097 + doe - 719468;
}

/**
 * The fast path for the server's own form, "YYYY-MM-DDTHH:MM:SS" (or the date alone):
 * digits read by char code, the day looked up once per date. Anything else (a zone, a
 * fraction, an out-of-range field) is NaN here and goes to Date.parse.
 */
function parseFast(iso: string, cache: { key: string; day: number }): number {
  const n = iso.length;
  if (n !== 19 && n !== 10) return NaN;
  let day: number;
  if (cache.key && iso.startsWith(cache.key)) day = cache.day;
  else {
    if (iso.charCodeAt(4) !== 45 || iso.charCodeAt(7) !== 45) return NaN;
    if (!(DIGIT(iso.charCodeAt(0)) && DIGIT(iso.charCodeAt(1)) && DIGIT(iso.charCodeAt(2)) && DIGIT(iso.charCodeAt(3)))) return NaN;
    if (!(DIGIT(iso.charCodeAt(5)) && DIGIT(iso.charCodeAt(6)) && DIGIT(iso.charCodeAt(8)) && DIGIT(iso.charCodeAt(9)))) return NaN;
    const y = d2(iso, 0) * 100 + d2(iso, 2);
    const m = d2(iso, 5);
    const d = d2(iso, 8);
    if (m < 1 || m > 12 || d < 1 || d > (m === 2 && isLeap(y) ? 29 : MONTH_DAYS[m - 1]!)) return NaN;
    day = daysFromCivil(y, m, d);
    cache.key = iso.slice(0, 10);
    cache.day = day;
  }
  if (n === 10) return day * 86_400;
  if (iso.charCodeAt(10) !== 84 || iso.charCodeAt(13) !== 58 || iso.charCodeAt(16) !== 58) return NaN;
  const c11 = iso.charCodeAt(11), c12 = iso.charCodeAt(12), c14 = iso.charCodeAt(14);
  const c15 = iso.charCodeAt(15), c17 = iso.charCodeAt(17), c18 = iso.charCodeAt(18);
  if (!(DIGIT(c11) && DIGIT(c12) && DIGIT(c14) && DIGIT(c15) && DIGIT(c17) && DIGIT(c18))) return NaN;
  const hh = (c11 - 48) * 10 + c12 - 48;
  const mm = (c14 - 48) * 10 + c15 - 48;
  const ss = (c17 - 48) * 10 + c18 - 48;
  if (hh > 23 || mm > 59 || ss > 59) return NaN;
  return day * 86_400 + hh * 3600 + mm * 60 + ss;
}

const single = { key: "", day: 0 };

/** Seconds since the epoch, reading a zone-less ISO string as UTC. NaN if unparsable. */
export function toEpoch(iso: string): number {
  const t = parseFast(iso, single);
  return Number.isNaN(t) ? parseSlow(iso) : t;
}

/** toEpoch over a whole axis; neighbours share a date, so each day is computed once. */
export function epochs(isos: readonly string[]): number[] {
  const cache = { key: "", day: 0 };
  const out = new Array<number>(isos.length);
  for (let i = 0; i < isos.length; i++) {
    const iso = isos[i]!;
    const t = parseFast(iso, cache);
    out[i] = Number.isNaN(t) ? parseSlow(iso) : t;
  }
  return out;
}

/** The zone-less ISO string the server expects for `from`/`to`. */
export function isoOf(epoch: number): string {
  return new Date(Math.round(epoch) * 1000).toISOString().slice(0, 19);
}

/** "2024-01-01", or "2024-01-01 13:45" when the time of day is not midnight. */
export function dateLabel(epoch: number): string {
  const iso = new Date(Math.round(epoch) * 1000).toISOString();
  const time = iso.slice(11, 16);
  return time === "00:00" ? iso.slice(0, 10) : `${iso.slice(0, 10)} ${time}`;
}


const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const DAY = 86_400;

/**
 * Axis labels for time ticks (epoch seconds), in UTC. `incr` is uPlot's tick step:
 * years for steps of a year or more, "Jan 2024" style for months (the year only on
 * January and the first tick), "Jan 5" for days, "13:00" within a day; the first
 * tick of a day or hour axis carries the year or the date.
 */
export function timeTicks(splits: number[], incr: number): string[] {
  return splits.map((s, i) => {
    const d = new Date(s * 1000);
    const y = d.getUTCFullYear();
    const m = d.getUTCMonth();
    if (incr >= 360 * DAY) return String(y);
    if (incr >= 28 * DAY) return m === 0 || i === 0 ? `${MONTHS[m]} ${y}` : MONTHS[m]!;
    const day = `${MONTHS[m]} ${d.getUTCDate()}`;
    // Days: the year on the first tick and on each new year.
    if (incr >= DAY) return i === 0 || (m === 0 && d.getUTCDate() === 1) ? `${day} ${y}` : day;
    // Within a day: the date on the first tick and at each midnight.
    const hm = d.toISOString().slice(11, 16);
    if (i === 0) return `${day} ${hm}`;
    return hm === "00:00" ? day : hm;
  });
}
