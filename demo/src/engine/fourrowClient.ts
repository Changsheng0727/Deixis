import type { FourrowPosition, FourrowReply, FourrowRequest, FourrowSolver } from "./fourrow";

export function createFourrowClient(): FourrowSolver {
  const worker = new Worker(new URL("./fourrow.worker.ts", import.meta.url), { type: "module" });
  const pending = new Map<number, { resolve: (scores: (number | null)[]) => void; reject: (error: Error) => void }>();
  let nextId = 0;

  worker.onmessage = (event: MessageEvent<FourrowReply>) => {
    const waiter = pending.get(event.data.id);
    if (!waiter) return;
    pending.delete(event.data.id);
    if (event.data.error) waiter.reject(new Error(event.data.error));
    else waiter.resolve(event.data.scores);
  };
  worker.onerror = (event) => {
    const error = new Error(event.message || "fourrow worker failed");
    for (const waiter of pending.values()) waiter.reject(error);
    pending.clear();
  };

  return {
    scores(position: FourrowPosition) {
      return new Promise((resolve, reject) => {
        nextId += 1;
        pending.set(nextId, { resolve, reject });
        worker.postMessage({ id: nextId, position } satisfies FourrowRequest);
      });
    },
  };
}
