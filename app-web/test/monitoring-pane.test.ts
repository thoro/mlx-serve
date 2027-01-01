import { flushSync } from "svelte";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { Feed } from "../src/lib/core/monitor-history";
import { mockApi } from "./support/mock-api";
import { mountApp } from "./support/mount";

let ui: Awaited<ReturnType<typeof mountApp>> | undefined;
afterEach(() => {
  ui?.unmount();
  vi.useRealTimers();
});
const text = (el: Element | null | undefined) => el?.textContent?.replace(/\s+/g, " ").trim() ?? "";
const START = Date.UTC(2026, 9, 8, 12, 0, 0);

function feed(seconds: number, extra: Partial<Feed> = {}): Feed {
  return {
    counters: { requests_success_total: seconds, requests_failed_total: 1, requests_rejected_total: 0, requests_cancelled_total: 2, generation_tokens_total: seconds * 50, prefill_tokens_total: 800, prompt_tokens_total: 1000, prefix_cache_queries_total: 10, prefix_cache_hits_total: 4, prefix_cache_tokens_total: 250 },
    gauges: { requests_running: 1, requests_waiting: 2, gpu_utilization_pct: 95, memory_mb: 2048, process_start_time_seconds: 1000, generation_tokens_live: seconds * 50, prefill_tokens_live: 0, requests_prefilling: 0, mlx_active_bytes: 3 * 1024 ** 3, mlx_cache_bytes: 512 * 1024 ** 2 },
    histograms: { time_to_first_token_seconds: { sum: 2, count: 4 }, decode_time_seconds: { sum: 1, count: 2 } },
    sessions: [
      { request_id: 1, model: "m/chat", phase: "decode", context_tokens: 100, context_length: 400, generated_tokens: 12, state_bytes: 1024 ** 3 },
      { request_id: 2, model: "<img src=x onerror=alert(1)>", phase: "cached", context_tokens: 50, cached_tokens: 50 },
    ],
    ...extra,
  };
}

async function monitoring(api = mockApi()) {
  ui = await mountApp({ hash: "#monitoring", api });
  vi.useFakeTimers({ toFake: ["Date"] });
  for (const s of [0, 1, 2, 3]) {
    vi.setSystemTime(START + s * 1000);
    ui.app.monitor.accept(feed(s));
  }
  flushSync();
  return ui;
}

describe("Monitoring pane", () => {
  it("shows the live cards", async () => {
    const ui = await monitoring();
    expect(text(ui.q("#monitor-badge"))).toBe("Live");
    expect(text(ui.q("#monitor-status"))).toBe("");
    expect(text(ui.q("#metric-decode"))).toBe("50");
    expect(text(ui.q("#metric-running"))).toBe("1");
    expect(text(ui.q("#metric-ttft"))).toBe("500");
    expect(text(ui.q("#metric-cache"))).toBe("40");
    expect(text(ui.q("#metric-memory"))).toBe("2,048");
    expect(text(ui.q("#detail-decode"))).toBe("500 ms avg · includes in-flight tokens");
    expect(text(ui.q("#detail-running"))).toBe("2 waiting · 1 req/s · 2 cancelled");
    expect(text(ui.q("#detail-cache"))).toBe("4 / 10 queries · 25% tokens reused");
    expect(text(ui.q("#detail-memory"))).toBe("Physical footprint · MLX 3 GiB active · 512 MiB pool");
  });

  it("colors the GPU meter by how loaded it is", async () => {
    const ui = await monitoring();
    expect(text(ui.q("#detail-gpu"))).toBe("Critical (≥90%)");
    const meter = ui.q<HTMLMeterElement>("#bar-gpu meter")!;
    expect([meter.getAttribute("data-level"), meter.getAttribute("value")]).toEqual(["critical", "95"]);
    expect(ui.q("#bar-prefill meter")!.hasAttribute("hidden")).toBe(true);
  });

  it("keeps the chats in the cache apart, closed, with their count and size, a hostile model name as text", async () => {
    const ui = await monitoring();
    const kept = [1, 2].map((i) => ({ request_id: 0, model: "<img src=x onerror=alert(1)>", phase: "cached", context_tokens: 100, context_length: 400, state_bytes: i * 1024 ** 3 }));
    ui.app.monitor.accept(feed(4, { sessions: kept }));
    flushSync();
    expect(ui.q("#monitor-kept")!.hasAttribute("open")).toBe(false);
    expect(text(ui.q("#monitor-kept summary"))).toBe("Kept chats · 2 · 3 GiB");
    const rows = ui.qa("#monitor-kept tbody tr");
    expect(rows.map((r) => [...r.children].map(text))[0]).toEqual(["<img src=x onerror=alert(1)>", "100 / 400 · 25%", "1 GiB"]);
    expect(ui.q("#monitor-kept img")).toBeNull();
    expect(rows[0]!.querySelector("meter")?.getAttribute("value")).toBe("25");
  });

  describe("the requests", () => {
    const request = (id: number, phase: string, waited_ms: number, prefill_ms: number, decode_ms: number, extra = {}) =>
      ({ request_id: id, model: "m/chat", client: "codex", phase, waited_ms, prefill_ms, decode_ms, context_tokens: 40100, context_length: 400000, cached_tokens: 0, generated_tokens: 0, ...extra });
    const look = (ui: Awaited<ReturnType<typeof mountApp>>, seconds: number, extra: Partial<Feed>) => {
      vi.setSystemTime(START + seconds * 1000);
      ui.app.monitor.accept(feed(seconds, extra));
      flushSync();
      return ui.qa("#monitor-live tbody tr").map((r) => [...r.children].map(text));
    };
    it("monitor chats show one idle row beside a live question while requests still count", async () => {
      const ui = await start();
      const last = request(10, "success", 100, 100, 100, { chat: 7, ended_ms_ago: 300, generated_tokens: 15 });
      const question = request(11, "decode", 0, 50, 50, { chat: 7, beside: true, generated_tokens: 4 });
      const rows = look(ui, 61, { sessions: [question], ended: [last] });
      expect(rows).toHaveLength(1);
      expect(rows[0]![0]).toContain("#7 codex");
      expect(rows[0]).toContain("Idle");
      expect(rows[0]).toContain("15");
      expect(text(ui.q("#monitor-doing"))).toBe("0 waiting, 0 reading, 1 writing");
      expect(ui.qa("#monitor-live th").map(text)).toContain("Turns");
      expect(ui.qa("#monitor-requests th").map(text)).toContain("Last active");
      const history = ui.qa("#monitor-requests tbody tr").map(r => [...r.children].map(text));
      expect(history.filter(r => r[0] === "#7")).toHaveLength(1);
      expect(history.find(r => r[0] === "#7")).toContain("19");
    });

    const start = async () => {
      const ui = await monitoring();
      vi.setSystemTime(START + 60000);
      ui.app.monitor.accept(feed(60, { sessions: [] }));
      return ui;
    };
    const bar = (ui: Awaited<ReturnType<typeof mountApp>>, row: number) => {
      const el = ui.qa("#monitor-live .request-bar")[row]!;
      return [el.getAttribute("aria-label"), ...[...el.children].map((i) => i.className.replace("state-", ""))];
    };

    it("shows the speed of now, and both speeds under the pointer, as long as the row lives", async () => {
      const ui = await start();
      const writing = (s: number, generated_tokens: number) => look(ui, 61 + s, { sessions: [request(7, "decode", 0, 0, 20000 + 1000 * s, { generated_tokens })] });
      writing(0, 200);
      expect(writing(4, 320)[0]![8]).toBe("30");
      const cell = ui.q("#monitor-live .request-speed")!;
      expect(ui.q("#monitor-live [role=tooltip]")).toBeNull();
      cell.dispatchEvent(new MouseEvent("mouseenter"));
      flushSync();
      const tip = () => [...ui.q("#monitor-live [role=tooltip]")!.children].map(text);
      expect(tip()).toEqual(["Right now", "30 tok/s", "Since start", "13 tok/s"]);
      writing(8, 320);
      expect(tip()).toEqual(["Right now", "0 tok/s", "Since start", "11 tok/s"]);
      expect(text(cell)).toBe("0");
      cell.dispatchEvent(new MouseEvent("mouseleave"));
      flushSync();
      expect(ui.q("#monitor-live [role=tooltip]")).toBeNull();
    });

    it("follows one from waiting to done in one row, a reading of 0.3 s included", async () => {
      const ui = await start();
      const older = (decode_ms: number) => request(7, "decode", 0, 400, decode_ms, { generated_tokens: 100 });
      const place = (rows: string[][]) => rows.map((r) => r[0]);
      let rows = look(ui, 61, { sessions: [older(5000), request(8, "waiting", 200, 0, 0, { prefill_tokens: null })] });
      expect(rows[0]).toEqual(["#8 codex", "Waiting", "", "0.2 s", "—", "—", "40,100 in all", "—", "—", "11%"]);
      expect(bar(ui, 0)).toEqual(["waiting 0.2 s", "waiting"]);
      expect(place(rows)).toEqual(["#8 codex", "#7 codex"]);

      rows = look(ui, 61.3, { sessions: [request(8, "prefill", 300, 200, 0, { prefill_tokens: 12000, prefill_tokens_done: 8192, cached_tokens: 28100 }), older(5300)] });
      expect(rows[0]).toEqual(["#8 codex", "Reading 68%", "", "0.3 s", "0.2 s", "—", "8,192 of 12,000 / 28,100", "—", "—", "11%"]);
      expect(place(rows)).toEqual(["#8 codex", "#7 codex"]);

      rows = look(ui, 63, { sessions: [older(7000), request(8, "decode", 300, 300, 1600, { prefill_tokens: 12000, prefill_tokens_done: 12000, cached_tokens: 28100, generated_tokens: 50 })] });
      expect(rows[0]).toEqual(["#8 codex", "Writing", "", "0.3 s", "0.3 s", "1.6 s", "12,000 / 28,100", "50", "31", "11%"]);
      expect(bar(ui, 0)).toEqual(["waited 0.3 s, read 0.3 s, writing 1.6 s", "waiting", "reading", "writing"]);
      expect(text(ui.q("#monitor-doing"))).toBe("0 waiting, 0 reading, 2 writing");

      const done = (ended_ms_ago: number) => ({ sessions: [older(8000)], ended: [request(8, "success", 300, 300, 2100, { generated_tokens: 60, ended_ms_ago })] });
      rows = look(ui, 64, done(500));
      expect(rows[0]!.slice(0, 6)).toEqual(["#8 codex", "Done", "", "0.3 s", "0.3 s", "2.1 s"]);
      expect(place(rows)).toEqual(["#8 codex", "#7 codex"]);
      expect(ui.qa("#monitor-live tbody tr").map((r) => r.classList.contains("ended"))).toEqual([true, false]);
      expect(place(look(ui, 93, done(29500)))).toEqual(["#8 codex", "#7 codex"]);
      expect(place(look(ui, 94, done(30500)))).toEqual(["#7 codex"]);
      expect(ui.qa("#monitor-requests tbody tr").map((r) => [...r.children].map(text)).filter((r) => r[0] === "#8").map((r) => [r[2], r[4], ...r.slice(5, 9)])).toEqual([["codex", "Done", "0.3 s", "0.3 s", "2.1 s", "2.7 s"]]);
    });

    it("says by a word how one ended, also when the page cannot know", async () => {
      const ui = await start();
      const ended = ["cancelled", "failed", "rejected"].map((phase, i) => request(11 + i, phase, 100, 0, 0, { ended_ms_ago: 100 }));
      look(ui, 61, { sessions: [request(10, "decode", 0, 100, 900)] });
      expect(look(ui, 62, { sessions: [], ended }).map((r) => r[1])).toEqual(["Refused", "Failed", "Cancelled", "No longer observed"]);
    });

    it("lists every one the server tells of, counts them, and says how many it left out", async () => {
      const ui = await start();
      const sessions = Array.from({ length: 64 }, (_, i) => request(100 + i, i < 40 ? "decode" : "waiting", 100, i < 40 ? 100 : 0, i < 40 ? 1000 : 0));
      const { gauges } = feed(61);
      expect(look(ui, 61, { sessions, gauges: { ...gauges, requests_unlisted: 9 } }).length).toBe(64);
      expect(text(ui.q("#monitor-doing"))).toBe("24 waiting, 0 reading, 40 writing, 9 more have no row here");
    });

    it("names the model beside the title, and in every row when there are two", async () => {
      const ui = await start();
      const heads = () => ui.qa("#monitor-live th").map(text);
      look(ui, 61, { sessions: [request(8, "decode", 0, 100, 900)] });
      expect([heads().includes("Model"), ui.qa("h2").map(text).includes("Requests m/chat")]).toEqual([false, true]);
      const rows = look(ui, 62, { sessions: [request(8, "decode", 0, 100, 1900), request(9, "decode", 0, 100, 900, { model: "m/other" })] });
      expect([heads().at(-1), ...rows.map((r) => r.at(-1))]).toEqual(["Model", "m/other", "m/chat"]);
    });

    it("shows what a server without the times tells", async () => {
      const ui = await start();
      const old = { request_id: 3, model: "m/chat", client: "codex", phase: "decode", context_tokens: 100, context_length: 400, cached_tokens: 60, generated_tokens: 12 };
      expect(look(ui, 61, { sessions: [old] })).toEqual([["#3 codex", "Writing", "", "—", "—", "—", "—", "12", "—", "25%"]]);
      expect(bar(ui, 0)).toEqual([""]);
    });
  });

  describe("while a prompt is read", () => {
    const prefill = async (gauges: Record<string, number>) => {
      const ui = await monitoring();
      for (const s of [4, 5]) {
        vi.setSystemTime(START + s * 1000);
        const f = feed(s);
        ui.app.monitor.accept({ ...f, gauges: { ...f.gauges, requests_prefilling: 1, prefill_tokens_forwarded: 800 + s * 9000, ...gauges } });
      }
      flushSync();
      return { ui, detail: text(ui.q("#detail-prefill")), meter: ui.q<HTMLMeterElement>("#bar-prefill meter")! };
    };

    it("in one chunk: how many tokens are being read, the rate of what was read, and no bar at 0 %", async () => {
      const { ui, detail, meter } = await prefill({ prefill_tokens_live: 0, prefill_tokens_expected: 8192 });
      expect(detail).toMatch(/^Prefilling · reading 8,192 tokens · /);
      expect(meter.hasAttribute("hidden")).toBe(true);
      expect(text(ui.q("#metric-prefill"))).toBe("9,000");
    });

    it("in many chunks: how far it is, on the bar as well", async () => {
      const { detail, meter } = await prefill({ prefill_tokens_live: 16384, prefill_tokens_expected: 32768 });
      expect(detail).toMatch(/^Prefilling · 16,384 forwarded · /);
      expect([meter.hasAttribute("hidden"), meter.getAttribute("value")]).toEqual([false, "50"]);
    });

    it("on an engine that does not say how much: only that it prefills", async () => {
      const { detail, meter } = await prefill({ prefill_tokens_live: 0, prefill_tokens_expected: 0 });
      expect(detail).toMatch(/^Prefilling · [\d,.—]+ tok\/s avg/);
      expect(meter.hasAttribute("hidden")).toBe(true);
    });
  });

  it("live charts run on over a missed second and break in an outage", async () => {
    const ui = await monitoring();
    // Pieces of each chart's line: the baseline has a path of its own.
    const pieces = () => ["decode", "prefill", "requests", "errors"].map((id) => ui.q(`#chart-${id} path:last-of-type`)!.getAttribute("d")!.split("M").length - 1);
    const at = (ms: number) => {
      vi.setSystemTime(START + ms);
      ui.app.monitor.accept(feed(ms / 1000));
      flushSync();
    };
    // Second 4 has two answers, second 5 none.
    for (const ms of [4000, 4900, 6100, 7000]) at(ms);
    expect(pieces()).toEqual([1, 1, 1, 1]);
    for (const ms of [14_000, 15_000]) at(ms);
    expect(pieces()).toEqual([2, 2, 2, 2]);
  });

  it("charts the last minute and reads a point with the arrow keys", async () => {
    const ui = await monitoring();
    const chart = ui.q("#chart-decode")!;
    expect(chart.getAttribute("role")).toBe("img");
    expect(text(ui.q("#chart-label-decode"))).toBe("Decode tok/s");
    const before = text(ui.q("#chart-value-decode"));
    expect(before).toMatch(/· 50$/);
    chart.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowLeft", bubbles: true }));
    flushSync();
    expect(text(ui.q("#chart-value-decode"))).not.toBe(before);
    expect(chart.querySelectorAll("path").length).toBe(2);
  });

  describe("a model with drafts", () => {
    // One answer a second: all tokens decoded so far, those drafts wrote, the drafts offered. Prose, then new code, then an idle second.
    const told = [[0, 0, 0], [520, 230, 610], [1030, 460, 1220], [1545, 690, 1840], [2430, 1320, 2660], [3320, 1960, 3470], [3320, 1960, 3470]];
    const run = async () => {
      const ui = await mountApp({ hash: "#monitoring" });
      vi.useFakeTimers({ toFake: ["Date"] });
      told.forEach(([decoded, kept, offered], s) => {
        vi.setSystemTime(START + s * 1000);
        const f = feed(s);
        Object.assign(f.counters, { generation_tokens_total: decoded, generation_tokens_decoded_total: decoded, draft_tokens_kept_total: kept, draft_tokens_offered_total: offered });
        ui.app.monitor.accept({ ...f, gauges: { ...f.gauges, generation_tokens_live: decoded! } });
      });
      flushSync();
      return ui;
    };
    const ids = () => ui!.qa(".monitor-chart .metric-spark").map((c) => c.id.replace("chart-", ""));
    const value = (id: string) => text(ui!.q(`#chart-value-${id}`)).replace(/^.* · /, "");

    it("shows its own tokens and the drafted ones stacked, and beside them tokens a round and the drafts kept", async () => {
      ui = await run();
      expect(ids()).toEqual(["decode", "round", "accepted", "prefill", "requests", "errors"]);
      expect(["round", "accepted"].map((id) => text(ui!.q(`#chart-label-${id}`)))).toEqual(["Tokens a round", "Drafts kept, %"]);
      // Seconds 2 to 6: 2290 tokens, 1500 of them drafted, of 2250 offered.
      expect(value("decode")).toBe("572.5");
      expect([text(ui.q("#chart-decode-own")), text(ui.q("#chart-decode-drafts"))]).toEqual(["197.5", "375 · 66%"]);
      expect([value("round"), value("accepted")]).toEqual(["2.9", "66.67"]);
      const chart = ui.q("#chart-decode")!;
      expect(chart.querySelectorAll("path").length).toBe(4);
      expect(chart.getAttribute("aria-label")).toMatch(/· 572\.5 Model's own 197\.5 From drafts 375 · 66%$/);
      // Three seconds back, over seconds 0 to 3: prose.
      for (let i = 0; i < 3; i++) chart.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowLeft", bubbles: true }));
      flushSync();
      expect([value("decode"), text(ui.q("#chart-decode-own")), text(ui.q("#chart-decode-drafts"))]).toEqual(["515", "285", "230 · 45%"]);
    });

    it("splits the longer ranges the same way", async () => {
      ui = await run();
      await ui.click(ui.qa<HTMLButtonElement>(".monitor-range button")[1]!);
      expect(ids()).toEqual(["decode", "round", "accepted", "prefill", "requests", "errors"]);
      expect([value("decode"), text(ui.q("#chart-decode-own")), text(ui.q("#chart-decode-drafts"))]).toEqual(["553.33", "226.67", "326.67 · 59%"]);
      expect([value("round"), value("accepted")]).toEqual(["2.44", "56.48"]);
    });

    it("a model without them shows nothing of it, in any range", async () => {
      const ui = await monitoring();
      for (const button of ui.qa<HTMLButtonElement>(".monitor-range button")) {
        await ui.click(button);
        expect(ids()).toEqual(["decode", "prefill", "requests", "errors"]);
        expect(ui.q(".chart-legend")).toBeNull();
      }
    });
  });

  it("switches the window and relabels the charts", async () => {
    const ui = await monitoring();
    const buttons = ui.qa<HTMLButtonElement>(".monitor-range button");
    expect(buttons.map((b) => [text(b), b.getAttribute("aria-pressed")])).toEqual([["Live", "true"], ["10m", "false"], ["30m", "false"], ["1h", "false"], ["24h", "false"]]);
    await ui.click(buttons[1]!);
    expect(buttons.map((b) => b.getAttribute("aria-pressed"))).toEqual(["false", "true", "false", "false", "false"]);
    expect(text(ui.q("#chart-label-decode"))).toBe("Generated tok/s");
    expect(text(ui.q("#monitor-totals"))).toContain("ok");
  });

  it("totals what it observed and what the server has done since startup", async () => {
    const ui = await monitoring();
    expect(text(ui.q("#monitor-since"))).toBe("Since server startup: 3 ok · 1 failed · 0 rejected · 2 cancelled");
    expect(text(ui.q("#monitor-totals"))).toMatch(/^In this window \(observed\): 3 ok/);
    expect(ui.qa("#monitor-by-model tbody tr").length).toBeGreaterThan(0);
  });

  it("keeps a table for requests it saw, with the model as plain text", async () => {
    const ui = await monitoring();
    const hostile = { request_id: 7, model: "<img src=x onerror=alert(1)>", client: "<b>cli</b>", phase: "prefill", context_tokens: 9 };
    vi.setSystemTime(START + 4000);
    ui.app.monitor.accept(feed(4, { sessions: [hostile] }));
    flushSync();
    const rows = ui.qa("#monitor-requests tbody tr").map((r) => [...r.children].map(text));
    expect(rows.map((r) => [r[0], r[2], r[3], r[4]])).toEqual([
      ["#7", "<b>cli</b>", "<img src=x onerror=alert(1)>", "Reading"],
      ["#1", "—", "m/chat", "No longer observed"],
    ]);
    expect(ui.q("#monitor-requests img, #monitor-requests b, #monitor-live img, #monitor-live small b")).toBeNull();
  });

  it("explains an unavailable feed and clears the live numbers", async () => {
    const ui = await monitoring();
    ui.app.monitor.failed(new Error("down"));
    flushSync();
    expect(text(ui.q("#monitor-badge"))).toBe("Unavailable");
    expect(text(ui.q("#monitor-status"))).toBe("Cannot reach server metrics. Check the server connection. Retrying every second.");
    expect(text(ui.q("#metric-decode"))).toBe("—");
    expect(text(ui.q("#monitor-live"))).toBe("Live requests unavailable.");
    expect(ui.q("#monitor-doing")).toBeNull();
  });

  it("lists the discovered models, loaded first, with their capabilities", async () => {
    const ui = await monitoring();
    await vi.waitFor(() => expect(ui.qa("#monitor-models tbody tr").length).toBe(2), { timeout: 3000 });
    expect(ui.qa("#monitor-models tbody tr").map((r) => [...r.children].map(text))).toEqual([
      ["m/chat", "Chat, Thinking, Vision", "—", "Ready"],
      ["m/other", "Chat", "—", "Unloaded"],
    ]);
  });

  it("says where history is kept", async () => {
    const ui = await monitoring();
    expect(text(ui.q("#monitor-storage"))).toMatch(/^(Checking storage…|History is )/);
  });
});
