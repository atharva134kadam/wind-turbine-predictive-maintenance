// ECharts wrappers that read colours from the CSS tokens (light/dark aware).
const live = new Set();
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

export function tokens() {
  return {
    s1: css("--series-1"), s2: css("--series-2"), s3: css("--series-3"), s4: css("--series-4"),
    crit: css("--crit"), warn: css("--warn"), good: css("--good"), ink: css("--ink"), ink2: css("--ink-2"),
    ink3: css("--ink-3"), grid: css("--grid"), axis: css("--axis"), surface: css("--surface"), line: css("--line"),
    soft: css("--accent-soft"),
    dark: getComputedStyle(document.documentElement).colorScheme === "dark",
    neutral: getComputedStyle(document.documentElement).colorScheme === "dark" ? "#5c636e" : "#c3c2b7",   // de-emphasised marks
    // sequential blue ramp (low -> high); dark mode starts near the surface and rises to light blue
    seq: getComputedStyle(document.documentElement).colorScheme === "dark"
      ? ["#1d2836", "#1c5cab", "#3987e5", "#9ec5f4"] : ["#f3f7fd", "#9ec5f4", "#3987e5", "#184f95"],
  };
}

export function base(extra = {}) {
  const t = tokens();
  return {
    backgroundColor: "transparent",
    textStyle: { fontFamily: "system-ui, -apple-system, Segoe UI, sans-serif", color: t.ink2 },
    grid: { left: 52, right: 18, top: 24, bottom: 34, containLabel: false },
    tooltip: { trigger: "axis", backgroundColor: t.surface, borderColor: t.line, textStyle: { color: t.ink, fontSize: 12 },
      axisPointer: { type: "line", lineStyle: { color: t.axis } } },
    animationDuration: 300,
    ...extra,
  };
}

export function axis(kind, extra = {}) {
  const t = tokens();
  return {
    type: kind, axisLine: { lineStyle: { color: t.axis } }, axisTick: { show: false },
    axisLabel: { color: t.ink3, fontSize: 11, hideOverlap: true }, splitLine: { lineStyle: { color: t.grid, width: 1 } },
    nameTextStyle: { color: t.ink3, fontSize: 11 }, ...extra,
  };
}

export function mount(el, option) {
  let c = echarts.getInstanceByDom(el);
  if (!c) { c = echarts.init(el, null, { renderer: "canvas" }); live.add(c); }
  c.setOption(option, true);
  return c;
}

export function disposeAll() {
  for (const c of live) { try { c.dispose(); } catch (e) { /* already gone */ } }
  live.clear();
}

window.addEventListener("resize", () => { for (const c of live) c.resize(); });
