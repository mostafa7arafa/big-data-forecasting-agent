// Dwell for the swarm's state changes (Plan W2 Task 9): a busy stream reports a
// model step, a tool, a progress line and the next model step within a few hundred
// milliseconds, and the creature must not flicker through all of them. A shown state
// holds for its dwell before another may replace it. Pure: no Vue imports, no DOM.
import type { SwarmState } from "./states";

/** A state and when it was shown, in the same clock as `nextMachine`'s now. */
export type Machine = { state: SwarmState; since: number };

/** How long each shown state is held before another may replace it (ms). */
export const DWELL_MS: Record<SwarmState, number> = {
  idle: 200,
  thinking: 600,
  querying: 500,
  forecasting: 500,
  comparing: 400,
  heatmap: 400,
  done: 300,
  unsure: 300,
};

export function machine(state: SwarmState, now: number): Machine {
  return { state, since: now };
}

/** The machine after `now`: the same record while the dwell holds, else the wanted state. */
export function nextMachine(m: Machine, wanted: SwarmState, now: number): Machine {
  if (wanted === m.state) return m;
  if (now - m.since < DWELL_MS[m.state]) return m;
  return { state: wanted, since: now };
}
