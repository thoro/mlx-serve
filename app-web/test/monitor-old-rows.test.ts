import { expect, it } from "vitest";
import { HistoryStorage, liveRequests, mergeDocs, trackRequests, type Doc, type Row, type Session } from "../src/lib/core/monitor-history";

const HOUR = 3600000;
const row = (key: number, startT: number, endT: number | null, lastT: number): Row =>
  ({ key: String(key), model: "m", client: "c", phase: endT === null ? "decode" : "success", startT, endT, lastT, ctx: 1, cached: 0, generated: 1 }) as Row;

/** Just enough of IndexedDB for one store and one key. */
function idb(kept: { doc?: unknown }) {
  const later = (f: () => void) => queueMicrotask(f);
  return {
    open: () => {
      const open: any = {};
      later(() => {
        open.result = {
          close: () => {},
          transaction: () => {
            const tx: any = {};
            tx.objectStore = () => ({
              get: () => {
                const get: any = {};
                later(() => ((get.result = kept.doc), get.onsuccess(), later(() => tx.oncomplete())));
                return get;
              },
              put: (doc: unknown) => (kept.doc = structuredClone(doc)),
            });
            return tx;
          },
        };
        open.onsuccess();
      });
      return open;
    },
  } as never;
}

it("requests that nobody saw end do not come back out of an older copy of the history", async () => {
  const now = Date.now(), night = now - 16 * HOUR;
  // Left behind by a page of last night that could not reach IndexedDB once.
  const old: Doc = { samples: [], rows: Array.from({ length: 32 }, (_, i) => row(6001 + i, night - 60000, null, night)) };
  const storage = new HistoryStorage("http://mac:11234", { indexedDB: idb({}), localStorage: { getItem: () => JSON.stringify(old), setItem: () => {} } });
  // Today: 250 requests have ended, 32 run.
  const running: Session[] = Array.from({ length: 32 }, (_, i) => ({ request_id: 251 + i, model: "m", phase: "decode", waited_ms: 0, prefill_ms: 0, decode_ms: 5000 + 1000 * i }));
  const today: Doc = { samples: [], rows: Array.from({ length: 250 }, (_, i) => row(1 + i, now - 600000 + 1000 * i, now - 300000 + 1000 * i, now - 300000 + 1000 * i)) };
  let doc = mergeDocs(await storage.load(), today, now);
  for (let s = 0; s < 3; s++) {
    doc = { ...doc, rows: trackRequests(doc.rows, running.map((r) => ({ ...r, decode_ms: r.decode_ms! + 1000 * s })), now + 1000 * s) };
    doc = mergeDocs(await storage.save(doc, now + 1000 * s), doc, now + 1000 * s);
    const shown = liveRequests(doc.rows, now + 1000 * s).filter((r) => r.endT === null).map((r) => Number(r.key));
    expect(shown).toEqual(Array.from({ length: 32 }, (_, i) => 251 + i));
  }
});
