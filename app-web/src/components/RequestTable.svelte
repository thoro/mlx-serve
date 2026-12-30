<script lang="ts" module>
  import { OUTCOMES, type Row } from "../lib/core/monitor-history";
  import { N, t } from "../lib/i18n/i18n";

  const STATES: Record<string, [string, string]> = {
    waiting: ["waiting", N("Waiting")],
    prefill: ["reading", N("Reading")],
    decode: ["writing", N("Writing")],
    success: ["done", N("Done")],
    cancelled: ["cancelled", N("Cancelled")],
    failed: ["failed", N("Failed")],
    rejected: ["failed", N("Refused")],
  };

  /** What a request does or how it ended: a name for its colour, and the word. */
  export function stateOf(row: Row): [string, string] {
    if (row.endT !== null && !OUTCOMES.has(row.phase)) return ["gone", t("No longer observed")];
    const [name, word] = STATES[row.phase] ?? ["gone", row.phase];
    return [name, t(word)];
  }
</script>

<script lang="ts">
  import { sharedAxis, type ChatRow } from "../lib/core/monitor-history";
  import { duration, fmt } from "../lib/format";

  let { id, label, rows, models }: { id: string; label: string; rows: ChatRow[]; models: boolean } = $props();
  const chats = $derived(rows.some(r => r.chat));
  const now = (row: Row, phase: string) => row.endT === null && row.phase === phase;
  const age = (row: Row) => (row.waited ?? 0) + (row.read ?? 0) + (row.wrote ?? 0);
  const axis = $derived(sharedAxis(rows.map(age)));
  const parts = (row: Row) => {
    const [waited, read, wrote] = [row.waited, row.read, row.wrote].map(duration);
    // A part it has not come to, or an older server does not tell, has no words.
    return [
      { name: "waiting", ms: row.waited, text: row.waited == null ? "" : now(row, "waiting") ? t("waiting %@", [waited]) : t("waited %@", [waited]) },
      { name: "reading", ms: row.read, text: now(row, "prefill") && row.read != null ? t("reading %@", [read]) : row.read ? t("read %@", [read]) : "" },
      { name: "writing", ms: row.wrote, text: now(row, "decode") && row.wrote != null ? t("writing %@", [wrote]) : row.wrote ? t("wrote %@", [wrote]) : "" },
    ];
  };
  const told = (row: Row) => parts(row).flatMap((p) => p.text || []).join(", ");
  const progress = (row: Row) => (now(row, "prefill") && row.fresh && row.done ? Math.floor((100 * row.done) / row.fresh) : null);
  const read = (row: Row) => {
    if (row.fresh == null) return row.phase === "waiting" ? t("%@ in all", [fmt(row.ctx)]) : "—";
    return `${progress(row) === null ? "" : t("%@ of ", [fmt(row.done)])}${fmt(row.fresh)} / ${fmt(row.cached)}`;
  };
  // Under a second the figure says more about the second than about the speed.
  const speed = (row: Row) => (row.generated && row.wrote && row.wrote >= 1000 ? (row.generated / (row.wrote / 1000)).toLocaleString(undefined, { maximumFractionDigits: row.generated / row.wrote < 0.01 ? 1 : 0 }) : "—");
</script>

<!-- svelte-ignore a11y_no_noninteractive_tabindex -->
<div {id} class="monitor-table request-table" class:with-model={models} tabindex="0" role="group" aria-label={label}>
  <table>
    <colgroup>
      <col class="col-request" />{#if chats}<col class="col-figure" />{/if}<col class="col-state" /><col /><col class="col-time" span="3" /><col class="col-read" /><col class="col-figure" span="3" />{#if models}<col class="col-model" />{/if}
    </colgroup>
    <thead>
      <tr>
        <th scope="col">{chats ? t("Chat") : t("Request")}</th>
        {#if chats}<th scope="col">{t("Turns")}</th>{/if}
        <th scope="col">{t("State")}</th>
        <th scope="col"><span class="request-axis">{#each [0, axis / 2, axis] as ms}<span>{duration(ms).replace(/ 00[sm]$/, "")}</span>{/each}</span></th>
        <th scope="col">{t("Waited")}</th>
        <th scope="col">{t("Read")}</th>
        <th scope="col">{t("Wrote")}</th>
        <th scope="col">{t("New / cached tokens")}</th>
        <th scope="col">{t("Written")}</th>
        <th scope="col">tok/s</th>
        <th scope="col">{t("Context")}</th>
        {#if models}<th scope="col">{t("Model")}</th>{/if}
      </tr>
    </thead>
    <tbody>
      {#each rows as row}
        {@const [name, word] = stateOf(row)}
        <tr class:ended={row.endT !== null}>
          <td title={row.client}><b>#{row.key}</b> <small>{row.client}</small></td>
          {#if chats}
            <td title={row.sides ? t("%@ side questions", [row.sides]) : undefined}>{row.turns ?? "—"}{row.sides ? ` +${row.sides}` : ""}</td>
          {/if}
          <td class="request-state" title={word}><i class="state-{name}"></i>{row.chat && row.endT !== null ? t("Idle") : word}{progress(row) === null ? "" : ` ${progress(row)}%`}</td>
          <td>
            <div class="request-bar" class:past={age(row) > axis} role="img" aria-label={told(row)} title={told(row)}>
              {#each parts(row) as part}{#if part.ms && part.ms >= 50}<i class="state-{part.name}" style:width="{Math.min(100, (100 * part.ms) / axis)}%"></i>{/if}{/each}
            </div>
          </td>
          {#each parts(row) as part}<td class="request-time" class:now={row.endT === null && part.name === name}>{part.text ? duration(part.ms) : "—"}</td>{/each}
          <td title={read(row)}>{read(row)}</td>
          <td>{row.generated ? fmt(row.generated) : "—"}</td>
          <td>{speed(row)}</td>
          <td title={row.limit ? `${fmt(row.ctx)} / ${fmt(row.limit)}` : fmt(row.ctx)}><small>{row.limit && row.ctx != null ? `${Math.ceil(Math.min(100, (100 * row.ctx) / row.limit))}%` : fmt(row.ctx)}</small></td>
          {#if models}<td title={row.model}>{row.model}</td>{/if}
        </tr>
      {/each}
    </tbody>
  </table>
</div>
