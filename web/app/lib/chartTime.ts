// Time on chart axes. Payload timestamps are ISO strings without a zone
// ("2024-01-01T00:00:00"); every chart reads them as UTC, for the axis and the labels
// alike, so no viewer's local zone can shift a month or a day.

const HAS_ZONE = /(Z|[+-]\d{2}:?\d{2})$/;

/** Seconds since the epoch, reading a zone-less ISO string as UTC. NaN if unparsable. */
export function toEpoch(iso: string): number {
  const s = iso.length === 10 ? `${iso}T00:00:00` : iso;
  return Date.parse(HAS_ZONE.test(s) ? s : `${s}Z`) / 1000;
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
