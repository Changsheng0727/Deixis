import wasmUrl from "connect-four-ai-wasm/connect_four_ai_wasm_bg.wasm?url";
import { createFourrowSolver, type FourrowReply, type FourrowRequest } from "./fourrow";

interface Scope {
  onmessage: ((event: MessageEvent<FourrowRequest>) => void) | null;
  postMessage(message: FourrowReply): void;
}

const scope = self as unknown as Scope;
const solver = await createFourrowSolver(wasmUrl);

scope.onmessage = (event) => {
  const { id, position } = event.data;
  solver.scores(position).then(
    (scores) => scope.postMessage({ id, scores }),
    (error: unknown) => scope.postMessage({ id, scores: [], error: String(error) }),
  );
};
