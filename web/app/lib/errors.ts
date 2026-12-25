// Error-message helpers shared across the agent composables.

export function messageOf(e: unknown): string {
  if (e instanceof Error) return e.message;
  if (typeof e === "string") return e;
  if (e && typeof e === "object" && "message" in e && typeof (e as { message: unknown }).message === "string") {
    return (e as { message: string }).message;
  }
  try {
    return JSON.stringify(e);
  } catch {
    return String(e);
  }
}

/** The server (409) or the SDK refused a run sent with "reject": the thread has one. */
export const isConflict = (e: unknown) => /already running a task|already in flight/i.test(messageOf(e));
