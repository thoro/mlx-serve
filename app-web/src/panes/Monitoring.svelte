<script lang="ts">
  import ChartCard from "../components/ChartCard.svelte";
  import DataTable, { type Cell } from "../components/DataTable.svelte";
  import Meter from "../components/Meter.svelte";
  import RequestTable, { stateOf } from "../components/RequestTable.svelte";
  import type { App } from "../lib/app.svelte";
  import { draftSeries, holdLast, liveRequests, number, modelTotals, rangeRows, rateSeries, windowTotals, type DraftFigures, type Numbers } from "../lib/core/monitor-history";
  import { bytes, duration, fmt, level } from "../lib/format";
  import { displayName, N, t } from "../lib/i18n/i18n";
  import { RANGES } from "../lib/state/monitor-workspace.svelte";

  let { app }: { app: App } = $props();
  const ws = $derived(app.monitor);
  const connection = $derived(app.connection);

  const cards = [
    ["decode", N("Decode"), "tok/s"],
    ["prefill", N("Prefill"), "tok/s"],
    ["running", N("Running requests"), ""],
    ["ttft", N("Time to first token"), N("ms avg")],
    ["cache", N("Cache hit rate"), "%"],
    ["gpu", N("GPU utilization"), "%"],
    ["memory", N("Process memory"), "MB"],
    ["generated", N("Generated total"), "tokens"],
  ] as const;

  const c = $derived(ws.feed?.counters ?? {});
  const g = $derived(ws.feed?.gauges ?? {});
  const h = $derived(ws.feed?.histograms ?? {});
  const rates = $derived(ws.rates);
  const avg = (key: string) => {
    const v = h[key];
    return v?.sum != null && v.count != null && v.count > 0 ? (v.sum / v.count) * 1000 : null;
  };
  const cache = $derived(c.prefix_cache_queries_total != null && c.prefix_cache_queries_total > 0 && c.prefix_cache_hits_total != null ? (100 * c.prefix_cache_hits_total) / c.prefix_cache_queries_total : null);
  const reuse = $derived(c.prompt_tokens_total != null && c.prompt_tokens_total > 0 && c.prefix_cache_tokens_total != null ? (100 * c.prefix_cache_tokens_total) / c.prompt_tokens_total : null);
  const values = $derived<Record<string, number | null | undefined>>({
    decode: rates?.decode,
    prefill: rates?.prefill,
    running: g.requests_running,
    ttft: avg("time_to_first_token_seconds"),
    cache,
    gpu: g.gpu_utilization_pct,
    memory: g.memory_mb,
    generated: rates?.live,
  });
  // One chunk can be the whole prompt: until it ends the server only knows how much it is reading.
  const prefilling = $derived(
    !g.requests_prefilling
      ? ""
      : t("Prefilling · ") + (g.prefill_tokens_live ? fmt(g.prefill_tokens_live) + t(" forwarded · ") : g.prefill_tokens_expected ? t("reading %@ tokens · ", [fmt(g.prefill_tokens_expected)]) : ""),
  );
  const details = $derived<Record<string, string>>({
    decode: t("%@ ms avg · %@", [fmt(avg("decode_time_seconds")), g.generation_tokens_live == null ? t("completed-token fallback") : t("includes in-flight tokens")]),
    prefill: t("%@%@ tok/s avg · %@ ms avg", [
      prefilling,
      fmt(rates?.averagePrefill),
      fmt(avg("prefill_time_seconds")),
    ]),
    running: t("%@ waiting · %@ req/s%@ · %@ cancelled", [fmt(g.requests_waiting), fmt(rates?.requests), (g.batched_group_size ?? 0) > 1 ? t(" · batch of ") + g.batched_group_size : "", fmt(c.requests_cancelled_total)]),
    ttft: t("%@ ms end-to-end avg · since startup", [fmt(avg("e2e_request_latency_seconds"))]),
    cache: t("%@ / %@ queries · %@% tokens reused", [fmt(c.prefix_cache_hits_total), fmt(c.prefix_cache_queries_total), fmt(reuse)]),
    gpu: values.gpu == null ? t("Current utilization unavailable") : level(values.gpu) === "normal" ? t("Current utilization") : level(values.gpu) === "critical" ? t("Critical (≥90%)") : t("High (≥70%)"),
    memory: t("Physical footprint · MLX %@ active · %@ pool", [bytes(g.mlx_active_bytes), bytes(g.mlx_cache_bytes)]),
    generated: t("%@ successful requests", [fmt(c.requests_success_total)]),
  });
  const prefillBar = $derived(g.requests_prefilling && g.prefill_tokens_expected && g.prefill_tokens_live ? (100 * g.prefill_tokens_live) / g.prefill_tokens_expected : null);
  const badge = $derived(ws.feed ? t("Live") : !ws.status || ws.status === "Connecting to metrics…" ? t("Connecting") : t("Unavailable"));

  const now = $derived(Math.floor(ws.now / 1000) * 1000);
  const from = $derived(now - ws.range);
  const samples = $derived(ws.doc.samples);
  const live = $derived(ws.range === 60000);
  // Live has a bucket a second, and three before the chart's first to hold a value from.
  const lead = $derived(live ? 3 : 0);
  const hold = (values: (number | null)[]) => (live ? holdLast(values, lead) : values);
  const series = (key: string) => rateSeries(samples, key, from - lead * 1000, now, 60 + lead);
  const liveSeconds = $derived(Array.from({ length: 63 }, (_, i) => ws.liveChart.findLast((s) => s.t === from + (i - 2) * 1000)));
  const liveSeries = (key: "decode" | "prefill") => hold(liveSeconds.map((s) => s?.[key] ?? null));
  const decode = $derived(live ? liveSeries("decode") : series("generation_tokens_total"));
  const figures = $derived(live ? liveSeconds.map((s) => s?.drafts) : draftSeries(samples, from, now, 60));
  const drafts = (key: keyof DraftFigures) => hold(figures.map((f) => f?.[key] ?? null));
  const accepted = $derived(drafts("accepted"));
  const drafted = $derived(accepted.some((v) => v !== null));
  const own = $derived.by(() => {
    if (!drafted) return undefined;
    const share = drafts("share");
    return decode.map((v, i) => (!v ? v : share[i] == null ? null : v * (1 - share[i])));
  });
  const failed = $derived(["requests_failed_total", "requests_rejected_total", "requests_cancelled_total"].map(series));
  const errors = $derived(hold(failed[0]!.map((_, i) => (failed.some((s) => s[i] === null) ? null : failed.reduce((a, s) => a + (s[i] as number), 0) * 60))));
  const inspect = (what: string) => t("%@ · point at a chart or use ← / → to inspect", [what]);
  const hint = (id: string) => inspect(ws.range === 60000 && (id === "decode" || id === "prefill") ? t("Live phase rates, one-second samples") : t("Completed-counter rates over wall time, 60 buckets"));
  const summary = (totals: Numbers) => t("%@ ok · %@ failed · %@ rejected · %@ cancelled", [fmt(totals.requests_success_total), fmt(totals.requests_failed_total), fmt(totals.requests_rejected_total), fmt(totals.requests_cancelled_total)]);
  const requests = $derived(ws.feed?.sessions == null ? [] : liveRequests(ws.doc.rows, ws.now));
  const names = $derived([...new Set(requests.map((r) => r.model))]);
  const listTitle = $derived(requests.some(r => r.chat) ? t("Conversations") : t("Requests"));
  const doing = $derived(
    [
      ["waiting", "waiting", N("%@ waiting")],
      ["reading", "prefill", N("%@ reading")],
      ["writing", "decode", N("%@ writing")],
    ].map(([name, phase, text]) => [name, t(text!, [ws.feed?.sessions?.filter(s => s.phase === phase).length ?? 0])]),
  );
  const several = $derived(names.length > 1 || (ws.models ?? []).filter((m) => m.state === "ready" || m.loaded === true).length > 1);
  const kept = $derived((ws.feed?.sessions ?? []).filter((s) => s.phase === "cached"));
  const keptRows = $derived(
    kept
      .toSorted((a, b) => a.model.localeCompare(b.model))
      .map((s): Cell[] => [
        s.model,
        {
          text: `${fmt(s.context_tokens)}${s.context_length ? ` / ${fmt(s.context_length)} · ${fmt(Math.min(100, (100 * (s.context_tokens ?? 0)) / s.context_length))}%` : ""}`,
          ...(s.context_length && s.context_tokens != null ? { meter: (100 * s.context_tokens) / s.context_length } : {}),
        },
        bytes(s.state_bytes),
      ]),
  );
  const modelRows = $derived.by(() => {
    const byModel = modelTotals(samples, from, now);
    return Object.keys(byModel)
      .sort()
      .map((k) => [k, fmt(byModel[k]!.requests_success_total), fmt(byModel[k]!.generation_tokens_total), fmt(byModel[k]!.prefill_tokens_total)]);
  });
  const history = $derived(rangeRows(ws.doc.rows, from, ws.now));
  const byChat = $derived(history.some(r => r.chat));
  const historyTitle = $derived(byChat ? t("Conversation history") : t("Request history"));
  const requestRows = $derived(
    history.map((r) => byChat ? [
      `#${r.key}`, r.client, r.model, fmt(r.turns ?? 1), new Date(r.startT).toLocaleString(), new Date(r.lastT).toLocaleString(),
      fmt(r.done), fmt(r.cached), fmt(r.generated), fmt(r.ctx),
    ] : [
      `#${r.key}`,
      new Date(r.startT).toLocaleString(),
      r.client,
      r.model,
      (r.endT === null && now - r.lastT > 2000 ? t("Last seen ") : "") + stateOf(r)[1],
      duration(r.waited),
      duration(r.read),
      duration(r.wrote),
      duration((r.endT ?? r.lastT) - r.startT),
      fmt(r.ctx),
      fmt(r.cached),
      fmt(r.generated),
    ]),
  );
  const discovered = $derived(
    (ws.models ?? [])
      .slice()
      .sort((a, b) => Number(b.state === "ready" || b.loaded === true) - Number(a.state === "ready" || a.loaded === true) || String(a.id).localeCompare(String(b.id)))
      .map((m) => [
        String(m.id),
        Array.isArray(m.capabilities) ? m.capabilities.filter((x) => typeof x === "string").map(displayName).join(", ") : "—",
        bytes(number(m.bytes_resident) || number(m.bytes_on_disk)),
        typeof m.state === "string" ? displayName(m.state) : m.loaded === true ? t("Loaded") : m.loaded === false ? t("Unloaded") : t("Not reported"),
      ]),
  );
</script>

<section class="monitoring-screen" aria-label={t("Monitoring")}>
  <div class="monitoring-heading">
    <div>
      <h1>{t("Monitoring")}</h1>
      <p class="section-description" id="monitor-server">{connection.serverName(ws.server?.name)} · {ws.server?.url}</p>
    </div>
    <span class="monitor-badge" id="monitor-badge">{badge}</span>
  </div>
  <p id="monitor-status" role="status">{t(ws.status)}</p>
  <div id="monitor-dashboard">
    <div class="monitor-grid">
      {#each cards as [id, label, unit]}
        <section class="metric-card">
          <h2>{t(label)}</h2>
          <p class="metric-reading"><strong id="metric-{id}">{fmt(values[id])}</strong> <span>{t(unit)}</span></p>
          <p class="metric-detail" id="detail-{id}">{details[id]}</p>
          <div id="bar-{id}">
            {#if id === "gpu"}<Meter value={g.gpu_utilization_pct} />{:else if id === "prefill"}<Meter value={prefillBar} />{/if}
          </div>
        </section>
      {/each}
    </div>
    <div class="monitor-range" role="group" aria-label={t("Monitoring range")}>
      {#each RANGES as [label, value]}<button aria-pressed={value === ws.range} onclick={() => (ws.range = value)}>{t(label)}</button>{/each}
    </div>
    <p id="monitor-chart-note" class="section-description">{new Date(from).toLocaleTimeString()} – {new Date(now).toLocaleTimeString()}</p>
    <div class="monitor-charts">
      <ChartCard id="decode" label={live ? t("Decode tok/s") : t("Generated tok/s")} values={decode} {own} {from} to={now} description={hint("decode")} />
      {#if drafted}
        <ChartCard id="round" label={t("Tokens a round")} values={drafts("round")} {from} to={now} description={inspect(t("Tokens a request gets from one decode step: one of the model's own and the drafts it kept"))} />
        <ChartCard id="accepted" label={t("Drafts kept, %")} values={accepted} {from} to={now} description={inspect(t("Drafted tokens the model kept, of those put before it"))} />
      {/if}
      <ChartCard id="prefill" label={t("Prefill tok/s")} values={live ? liveSeries("prefill") : series("prefill_tokens_total")} {from} to={now} description={hint("prefill")} />
      <ChartCard id="requests" label={t("Successful requests / min")} values={hold(series("requests_success_total")).map((n) => (n === null ? null : n * 60))} {from} to={now} description={hint("requests")} />
      <ChartCard id="errors" label={t("Failed + rejected + cancelled / min")} values={errors} {from} to={now} description={hint("errors")} />
    </div>
    <p id="monitor-totals" class="monitor-totals">{t("In this window (observed): ") + (samples.length > 1 ? summary(windowTotals(samples, from, now)) : "—")}</p>
    <p id="monitor-since" class="monitor-totals">{t("Since server startup: ") + summary(ws.feed?.counters ?? {})}</p>
    <section class="monitor-section">
      <h2>{listTitle} <small>{several ? "" : names[0]}</small></h2>
      {#if ws.feed?.sessions}
        <p id="monitor-doing" class="request-counts">
          {#each doing as [name, text], i}<span><i class="state-{name}"></i>{text}{i < 2 || g.requests_unlisted ? ", " : ""}</span>{/each}
          {#if g.requests_unlisted}<span>{t("%@ more have no row here", [fmt(g.requests_unlisted)])}</span>{/if}
        </p>
      {/if}
      {#if requests.length}
        <RequestTable id="monitor-live" label={listTitle} rows={requests} models={several} />
      {:else}
        <p id="monitor-live" class="section-description">{ws.feed?.sessions == null ? t("Live requests unavailable.") : t("No requests.")}</p>
      {/if}
    </section>
    <details class="monitor-section" id="monitor-kept">
      <summary>{t("Kept chats · %@ · %@", [kept.length, bytes(kept.reduce((sum, s) => sum + (s.state_bytes ?? 0), 0))])}</summary>
      <DataTable id="monitor-sessions" label={t("Kept chats")} heads={[t("Model"), t("Context"), t("KV + state")]} rows={keptRows} empty={t("No kept chats.")} />
    </details>
    <section class="monitor-section">
      <h2>{t("By model")}</h2>
      <DataTable id="monitor-by-model" label={t("By model")} heads={[t("Model"), t("Requests"), t("Generated"), t("Prefill")]} rows={modelRows} empty={t("No observed requests in this range.")} />
    </section>
    <section class="monitor-section">
      <h2>{historyTitle}</h2>
      <DataTable
        id="monitor-requests"
        label={historyTitle}
        heads={byChat ? [t("Chat"), t("Client"), t("Model"), t("Turns"), t("Started"), t("Last active"), t("Read"), t("Cached"), t("Written"), t("Context")] : [t("Request"), t("Started"), t("Client"), t("Model"), t("State"), t("Waited"), t("Read"), t("Wrote"), t("Duration"), t("Context"), t("Cached"), t("Generated")]}
        rows={requestRows}
        empty={t("No observed requests in this range.")}
      />
    </section>
  </div>
  <details class="monitor-notes">
    <summary>{t("History is collected in this browser while the page is open.")}</summary>
    <p class="monitor-note">{t("Collects every second while this page is open, including other panes. Hidden tabs may be throttled. History covers observed data only; the server keeps the last 32 requests that ended and no more. Short outages may be averaged; gaps over 5 minutes and restarts are not bridged. Samples are kept for 24 hours, thinned to minutes after 1 hour. Model attribution is approximate under concurrency. “No longer observed”: the page missed how the request ended; its figures are the last ones seen. Latest 50 matching rows shown (up to 2,000 closed requests retained). “+2” counts questions asked beside a chat. A chat that fell out of the cache starts a new row.")}</p>
    <p id="monitor-storage" class="section-description">
      {ws.where === "memory" ? t("History is in memory only and will be lost on reload.") : ws.where === "Checking storage…" ? t(ws.where) : t("History is stored in this browser (%@), separately for each server URL and mount.", [ws.where])}
    </p>
  </details>
  <section class="monitor-section">
    <h2>{t("Models")}</h2>
    <DataTable
      id="monitor-models"
      label={t("Discovered models")}
      heads={[t("Model"), t("Capabilities"), t("Size"), t("State")]}
      rows={discovered}
      empty={ws.models === null ? t("Models unavailable. Retrying…") : t("No models discovered.")}
    />
  </section>
</section>
