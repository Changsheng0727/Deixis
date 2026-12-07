export type GameMode = 'grandmaster' | 'minimax' | 'apprentice';
export type RuleVariant = 'normal' | 'misere';
export type ThemeVariant = 'terracotta' | 'slate' | 'bone' | 'amber';

export interface Move {
  player: 'human' | 'ai';
  heapIndex: number;
  count: number;
  remainingInHeap: number;
  heapsAfter: number[];
  nimSumBefore: number;
  nimSumAfter: number;
  timestamp: number;
  durationMs?: number;
  isMistake?: boolean;
  explanation?: string;
}

export interface GameState {
  heaps: number[];
  initialHeaps: number[];
  currentTurn: 'human' | 'ai';
  winner: 'human' | 'ai' | null;
  history: Move[];
  isThinking: boolean;
  gameStatus: 'idle' | 'playing' | 'game_over';
  ruleVariant: RuleVariant;
  aiMode: GameMode;
  startingPlayer: 'human' | 'ai';
  turnStartTime: number;
  showHint: boolean;
}

export interface SessionStats {
  totalMatches: number;
  playerWins: number;
  aiWins: number;
  currentStreak: number;
  bestStreak: number;
  totalMoveTimeMs: number;
  totalHumanMoves: number;
  averageMoveSpeedSec: number;
}

export interface GameLogEntry {
  gameId: string;
  timestamp: string;
  initialHeaps: number[];
  ruleVariant: RuleVariant;
  aiMode: GameMode;
  winner: 'human' | 'ai';
  totalTurns: number;
  moves: Move[];
  mistakesCount: number;
}

export interface BinaryRow {
  heapIndex: number;
  count: number;
  binaryString: string;
  bits: number[];
}

export interface OptimalMoveResult {
  heapIndex: number;
  takeCount: number;
  targetHeapSize: number;
  nimSum: number;
  isWinningPosition: boolean;
  explanation: string;
  isMisereSpecialCase?: boolean;
}

export interface GameTreeNode {
  id: string;
  state: number[];
  turn: 'max' | 'min';
  score: number;
  moveMade?: { heapIndex: number; count: number };
  children: GameTreeNode[];
  isPruned?: boolean;
  depth: number;
}

export interface SimulationResult {
  totalGames: number;
  aiWins: number;
  humanWins: number;
  winRate: number;
  testCases: {
    initialHeaps: number[];
    isWinningStart: boolean;
    winner: string;
    turns: number;
  }[];
  verdict: 'PASSED' | 'FAILED';
  durationMs: number;
}

export interface GitCommit {
  hash: string;
  author: string;
  email: string;
  date: string;
  message: string;
  stage: string;
  filesChanged: string[];
}
