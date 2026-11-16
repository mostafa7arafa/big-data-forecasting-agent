// A stand-in for uPlot in happy-dom (no canvas). Records every instance and its opts.
export const instances: FakeUPlot[] = [];

export class FakeUPlot {
  static tzDate(d: Date) {
    return d;
  }
  static paths = { bars: () => () => null, linear: () => () => null };
  root = document.createElement("div");
  over = document.createElement("div");
  // Any drawing call is a no-op (the fan's overlay draws through the context).
  ctx = new Proxy({} as Record<string, unknown>, {
    get: (t, k) => (k in t ? t[k as string] : () => ({ width: 0 })),
    set: (t, k, v) => ((t[k as string] = v), true),
  }) as unknown as CanvasRenderingContext2D;
  bbox = { left: 0, top: 0, width: 100, height: 100 };
  cursor = { idx: null as number | null, left: -1, top: -1 };
  select = { left: 0, width: 0, top: 0, height: 0 };
  scales = { x: { min: 0, max: 1 } };
  redraws = 0;
  destroyed = false;
  constructor(
    public opts: any,
    public data: any,
    target: HTMLElement,
  ) {
    this.root.appendChild(document.createElement("canvas"));
    this.root.appendChild(this.over);
    target.appendChild(this.root);
    instances.push(this);
  }
  setSize() {}
  setData(d: any) {
    this.data = d;
  }
  setSelect() {}
  setScale() {}
  redraw() {
    this.redraws++;
  }
  valToPos() {
    return 0;
  }
  posToVal() {
    return 0;
  }
  destroy() {
    this.destroyed = true;
    this.root.remove();
  }
}
