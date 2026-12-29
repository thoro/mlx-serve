import { describe, expect, it } from "vitest";
import { draftFigures, draftSeries, holdLast, liveRates, liveRequests, makeSample, mergeDocs, modelTotals, rangeRows, rateSeries, sharedAxis, trackRequests, windowTotals } from "../src/lib/core/monitor-history";

const feed = (n: number, gauges: Record<string, number> = {}) =>
  ({
    counters: { generation_tokens_total: n, requests_success_total: n, prefill_tokens_total: n },
    gauges: { process_start_time_seconds: 1, generation_tokens_live: n, prefill_tokens_live: 0, requests_running: 1, ...gauges },
    histograms: { prefill_time_seconds: { sum: 2, count: 1 } },
    sessions: [],
  }) as never;
const sample = (t: number, n: number, g: Record<string, number> = {}) => makeSample(t, feed(n, g));

describe("live rates", () => {
  it("use elapsed seconds, active counters and completed prefill time", () => {
    const current = feed(100, { prefill_tokens_forwarded: 300 });
    expect(liveRates([{ t: 0, at: null, live: 20, pre: 100, req: 60 }], current, 4000)).toEqual({
      decode: 20,
      prefill: 50,
      requests: 10,
      averagePrefill: 50,
      drafts: { share: null, round: null, accepted: null },
      live: 100,
      pre: 300,
    });
  });

  it("a page refresh and a live tick agree on idle and prefill completion", () => {
    const old = [{ t: 0, at: null, live: 20, pre: 100, req: 1 }];
    liveRates(old, feed(100, { prefill_tokens_forwarded: 300 }), 4000);
    const idle = feed(100, { requests_running: 0, prefill_tokens_live: 0 });
    for (const samples of [old, []]) {
      const rates = liveRates(samples, idle, 5000);
      expect(rates.decode).toBe(0);
      expect(rates.prefill).toBe(0);
      expect(rates.averagePrefill).toBe(50);
    }
    // A fresh page has no delta baseline for an active decode; unknown is not a remembered rate.
    expect(liveRates([], feed(100), 5000).decode).toBeNull();
    expect(liveRates(old, feed(100), 5000).prefill).toBe(0);
    const history = [sample(0, 0), sample(1000, 10), sample(4000, 40)];
    expect(rateSeries(JSON.parse(JSON.stringify(history)), "generation_tokens_total", 0, 4000, 4)).toEqual(
      rateSeries(history, "generation_tokens_total", 0, 4000, 4),
    );
  });

  it("zero work yields zero; missing samples, zero elapsed and counter reset stay unknown", () => {
    const before = [{ t: 1000, at: null, live: 20, pre: 10, req: 5 }];
    expect(liveRates(before, feed(20), 2000).decode).toBe(0);
    expect(liveRates(before, feed(10), 2000).decode).toBeNull();
    expect(liveRates(before, feed(30), 1000).decode).toBeNull();
    expect(liveRates(before, feed(30), 302000).decode).toBeNull();
    expect(liveRates([], feed(30), 2000).decode).toBeNull();
  });

  it("prefill counts what was read, though no poll saw a prefill's progress", () => {
    const before = [{ t: 0, at: null, live: 0, pre: 50_000, req: 0 }];
    // One-chunk prompts: `prefill_tokens_live` is 0 at every poll, before, during and after them.
    for (const requests_prefilling of [0, 1])
      expect(liveRates(before, feed(0, { requests_prefilling, prefill_tokens_live: 0, prefill_tokens_forwarded: 90_000 }), 10_000).prefill).toBe(4000);
    // A server without the gauge: the completed requests' tokens.
    expect(liveRates([{ t: 0, at: null, live: 0, pre: 100, req: 0 }], feed(500), 10_000).prefill).toBe(40);
  });

  it("the live gauges' change is over the server's clock: a late poll does not bend a steady rate", () => {
    const polls = [0, 1000, 2000, 3000, 4000].map((t) => ({ t, at: 70_000 + t, live: t, pre: t, req: 0 }));
    // Asked at 5 s, answered at 7: the gauges are those of 5 s.
    const rates = liveRates(polls, feed(0, { live_sampled_ms: 75_000, generation_tokens_live: 5000, prefill_tokens_forwarded: 5000 }), 7000);
    expect([rates.decode, rates.prefill]).toEqual([1000, 1000]);
  });
});

describe("what drafts wrote", () => {
  const none = { share: null, round: null, accepted: null };
  it("is a share of the tokens, tokens a step and a share of the drafts; nothing written or offered is unknown, not 0", () => {
    expect(draftFigures({ decoded: 200, kept: 120, offered: 160 })).toEqual({ share: 0.6, round: 2.5, accepted: 75 });
    // A model without drafts says one token a step.
    expect(draftFigures({ decoded: 200, kept: 0, offered: 0 })).toEqual({ share: 0, round: 1, accepted: null });
    expect(draftFigures({ decoded: 0, kept: 0, offered: 0 })).toEqual(none);
    expect(draftFigures({ decoded: null, kept: null, offered: null })).toEqual(none);
    // An engine that tells its drafts at a request's end: never more than all the tokens.
    expect(draftFigures({ decoded: 50, kept: 400, offered: 800 })).toEqual({ share: 1, round: null, accepted: 50 });
  });

  const at = (decoded: number, kept: number, offered: number) => {
    const d = feed(decoded) as { counters: Record<string, number> };
    Object.assign(d.counters, { generation_tokens_decoded_total: decoded, draft_tokens_kept_total: kept, draft_tokens_offered_total: offered });
    return d as never;
  };
  const live = (t: number, decoded: number, kept: number, offered: number) => ({ t, at: null, live: decoded, pre: 0, req: 0, c: (at(decoded, kept, offered) as { counters: Record<string, number> }).counters });

  it("live: over the speed's own four seconds, unknown over a restart and on a fresh page", () => {
    // One second of new code between prose: the window leaves out what came before it.
    const polls = [live(0, 0, 0, 0), live(1000, 1000, 100, 500), live(2000, 1500, 400, 800), live(3000, 2000, 700, 1100), live(4000, 2500, 1000, 1400)];
    expect(liveRates(polls, at(3000, 1300, 1700), 5000).drafts).toEqual({ share: 0.6, round: 2.5, accepted: 100 });
    expect(liveRates(polls, at(10, 2, 3), 5000).drafts).toEqual(none);
    expect(liveRates([], at(3000, 1300, 1700), 5000).drafts).toEqual(none);
  });

  it("in the history: bucket by bucket, unknown where it was not told", () => {
    const old = sample(0, 0);
    delete old.c.draft_tokens_kept_total;
    const samples = [old, ...[[1000, 100, 0, 0], [2000, 200, 60, 80], [3000, 200, 60, 80], [4000, 300, 60, 80]].map(([t, d, k, o]) => makeSample(t!, at(d!, k!, o!)))];
    expect(draftSeries(samples, 0, 4000, 4)).toEqual([none, { share: 0.6, round: 2.5, accepted: 75 }, none, { share: 0, round: 1, accepted: null }]);
  });
});

describe("the live charts' seconds", () => {
  it("a second without an answer holds the last known value for three seconds; a longer gap stays", () => {
    const _ = null;
    expect(holdLast([5, _, 6, _, _, _, 7], 0)).toEqual([5, 5, 6, 6, 6, 6, 7]);
    expect(holdLast([5, _, _, _, _, _, 7, _], 0)).toEqual([5, 5, 5, 5, _, _, 7, 7]);
    expect(holdLast([_, 0, _], 0)).toEqual([_, 0, 0]);
    // The seconds before the chart's first are only looked at.
    expect(holdLast([5, _, _, _, 8], 3)).toEqual([5, 8]);
  });
});

describe("history", () => {
  it("buckets never interpolate through gaps, restarts or decreases", () => {
    const before = sample(0, 10);
    for (const after of [sample(1000, 20, { process_start_time_seconds: 2 }), sample(1000, 1), sample(301000, 20)]) {
      expect(rateSeries([before, after], "generation_tokens_total", 0, after.t, 1)).toEqual([null]);
      expect(windowTotals([before, after], 0, after.t).generation_tokens_total).toBe(0);
    }
    expect(rateSeries([before, sample(300000, 20)], "generation_tokens_total", 0, 300000, 1)[0]).toBe(10 / 300);
    const missing = sample(1000, 20);
    (missing.c as Record<string, number | null>).generation_tokens_total = null;
    expect(rateSeries([before, missing], "generation_tokens_total", 0, 1000, 1)).toEqual([null]);
  });

  it("rates use counter deltas and measured time, not poll counts", () => {
    const samples = [sample(0, 0), sample(1000, 10), sample(4000, 40)];
    expect(rateSeries(samples, "generation_tokens_total", 0, 4000, 4)).toEqual([10, null, null, 10]);
    expect(windowTotals(samples, 1000, 4000).generation_tokens_total).toBe(30);
  });

  it("merged history deduplicates tabs, retains 24 hours and preserves gap/reset edges", () => {
    const now = 86400000;
    const samples = [sample(-1000, 0), sample(1000, 1), sample(2000, 2), sample(3000, 0), sample(4000, 1), sample(5000, 2), sample(600000, 3), sample(now - 1000, 4), sample(now, 5)];
    const merged = mergeDocs({ samples, rows: [] } as never, { samples: [sample(now, 5)], rows: [] } as never, now);
    expect(merged.samples.map((s) => s.t)).toEqual([1000, 2000, 3000, 5000, 600000, now - 1000, now]);
  });

  it("sessions track observed request ids, close departures, and exclude cached slots", () => {
    const s = { model: "m", phase: "prefill", request_id: 9, client: "codex", context_tokens: 10, context_length: 100, cached_tokens: 0, generated_tokens: 0 };
    let rows = trackRequests([], [s, { ...s, request_id: 0, phase: "cached" }] as never, 1000);
    rows = trackRequests(rows, [{ ...s, phase: "decode", generated_tokens: 5 }] as never, 2000);
    expect(rows.length).toBe(1);
    expect(rows[0]!.generated).toBe(5);
    expect(rows[0]!.endT).toBeNull();
    rows = trackRequests(rows, [], 3000);
    expect(rows[0]!.endT).toBe(3000);
    expect(rangeRows(rows, 1500, 2500).length).toBe(1);
    expect(rangeRows(rows, 3001, 4000).length).toBe(0);
  });

  describe("a request's row, by the server's times", () => {
    const s = (id: number, phase: string, waited_ms: number, prefill_ms = 0, decode_ms = 0, extra = {}) => ({ request_id: id, model: "m", client: "codex", phase, waited_ms, prefill_ms, decode_ms, ...extra }) as never;
    const times = (r: { waited?: number | null; read?: number | null; wrote?: number | null }) => [r.waited, r.read, r.wrote];

    it("is one from its arrival to its end, and shows a reading no look saw", () => {
      let rows = trackRequests([], [s(5, "waiting", 200)], 10000);
      expect([rows[0]!.startT, ...times(rows[0]!)]).toEqual([9800, 200, 0, 0]);
      rows = trackRequests(rows, [s(5, "decode", 300, 300, 600)], 11000);
      rows = trackRequests(rows, [], 12000, false, [s(5, "cancelled", 300, 300, 900, { ended_ms_ago: 700 })]);
      expect(rows.map((r) => [r.key, r.phase, r.startT, r.endT, ...times(r)])).toEqual([["5", "cancelled", 9800, 11300, 300, 300, 900]]);
      // The server tells it again at every look: the end stays where it was.
      rows = trackRequests(rows, [], 13000, false, [s(5, "cancelled", 300, 300, 900, { ended_ms_ago: 1690 })]);
      expect(rows.map((r) => r.endT)).toEqual([11300]);
    });

    it("comes first when it arrived last, and stays 30 s after its end", () => {
      let rows = trackRequests([], [s(5, "decode", 0, 100, 9000), s(7, "waiting", 100), s(6, "prefill", 100, 50)], 10000);
      expect(liveRequests(rows, 10000).map((r) => r.key)).toEqual(["7", "6", "5"]);
      rows = trackRequests(rows, [s(6, "decode", 100, 50, 900), s(7, "prefill", 900)], 11000, false, [s(5, "success", 0, 100, 9900, { ended_ms_ago: 100 })]);
      expect(liveRequests(rows, 11000).map((r) => [r.key, r.phase])).toEqual([["7", "prefill"], ["6", "decode"], ["5", "success"]]);
      expect(liveRequests(rows, 10900 + 29999).map((r) => r.key)).toEqual(["7", "6", "5"]);
      expect(liveRequests(rows, 10900 + 30000).map((r) => r.key)).toEqual(["7", "6"]);
    });

    it("goes on when a look missed it, and is another one's when a new server counts from 1 again", () => {
      let rows = trackRequests([], [s(1, "decode", 0, 100, 900)], 1000);
      rows = trackRequests(rows, [], 2000);
      expect(rows[0]!.endT).toBe(2000);
      rows = trackRequests(rows, [s(1, "decode", 0, 100, 2900)], 3000);
      expect(rows.map((r) => [r.startT, r.endT])).toEqual([[0, null]]);
      rows = trackRequests(rows, [s(1, "prefill", 0, 100)], 9000, true);
      expect(rows.map((r) => [r.startT, r.endT])).toEqual([[0, 3000], [8900, null]]);
    });

    it("ended when it was last seen, when the page looks again much later", () => {
      const rows = trackRequests(trackRequests([], [s(1, "decode", 0, 100, 900)], 1000), [], 60000);
      expect([rows[0]!.phase, rows[0]!.endT]).toEqual(["decode", 1000]);
    });

    it("is open while one tab still sees it well after another took it for ended", () => {
      const row = trackRequests([], [s(1, "decode", 0, 100, 900)], 1000)[0]!;
      const merged = (lastT: number) => mergeDocs({ samples: [], rows: [{ ...row, endT: 2000, lastT: 2000 }] }, { samples: [], rows: [{ ...row, lastT }] }, 9000).rows.map((r) => r.endT);
      expect(merged(2500)).toEqual([2000]);
      expect(merged(5000)).toEqual([null]);
    });

    it("shares an axis that one long request does not stretch", () => {
      expect(sharedAxis([])).toBe(10000);
      expect(sharedAxis([200, 14000])).toBe(20000);
      expect(sharedAxis([...Array(18).fill(50000), 3e6, 4e6])).toBe(60000);
      expect(sharedAxis([1e9])).toBe(86400000);
    });
  });

  it("per-model totals attribute completed deltas to the departing model", () => {
    const a = sample(0, 0), b = sample(1000, 10), c = sample(2000, 20);
    a.m = "alpha";
    c.m = "beta";
    expect(modelTotals([a, b, c], 0, 2000).alpha!.generation_tokens_total).toBe(10);
    expect(modelTotals([a, b, c], 0, 2000).beta!.generation_tokens_total).toBe(10);
  });
});
