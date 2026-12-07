import { createFourrowClient } from "../engine/fourrowClient";
import type { Driver, First } from "./driver";
import { FourrowDriver } from "./fourrow";
import { SticksDriver } from "./sticks";
import { ThreeDriver } from "./three";

export type AdversarialGame = "fourrow" | "sticks" | "three";

export function createDriver(game: AdversarialGame, first: First = "person"): Driver {
  if (game === "fourrow") return new FourrowDriver(createFourrowClient(), first);
  if (game === "sticks") return new SticksDriver(first);
  return new ThreeDriver(first);
}
