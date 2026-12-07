import { BinaryRow, GameTreeNode, OptimalMoveResult, RuleVariant, SimulationResult } from '../types';

/**
 * Calculates the classic Nim-sum (bitwise XOR of all heap sizes).
 */
export function calculateNimSum(heaps: number[]): number {
  return heaps.reduce((acc, curr) => acc ^ curr, 0);
}

/**
 * Generates binary decomposition matrix for educational visualization.
 */
export function getBinaryDecomposition(heaps: number[], bitLength = 4): {
  rows: BinaryRow[];
  columnSums: number[];
  columnParity: ('EVEN' | 'ODD')[];
  nimSum: number;
  nimSumBits: number[];
} {
  // Find max value to determine bit length if needed
  const maxVal = Math.max(...heaps, 1);
  const minRequiredBits = Math.max(bitLength, Math.floor(Math.log2(maxVal)) + 1);
  const bitsCount = Math.min(Math.max(minRequiredBits, 4), 6);

  const rows: BinaryRow[] = heaps.map((count, heapIndex) => {
    const bits: number[] = [];
    for (let bit = bitsCount - 1; bit >= 0; bit--) {
      bits.push((count >> bit) & 1);
    }
    const binaryString = count.toString(2).padStart(bitsCount, '0');
    return { heapIndex, count, binaryString, bits };
  });

  const columnSums = new Array(bitsCount).fill(0);
  rows.forEach((row) => {
    row.bits.forEach((bit, colIndex) => {
      columnSums[colIndex] += bit;
    });
  });

  const columnParity: ('EVEN' | 'ODD')[] = columnSums.map((sum) =>
    sum % 2 === 0 ? 'EVEN' : 'ODD'
  );

  const nimSum = calculateNimSum(heaps);
  const nimSumBits: number[] = [];
  for (let bit = bitsCount - 1; bit >= 0; bit--) {
    nimSumBits.push((nimSum >> bit) & 1);
  }

  return {
    rows,
    columnSums,
    columnParity,
    nimSum,
    nimSumBits,
  };
}

/**
 * Checks if the current state is an N-position (winning for next player) or P-position (losing).
 */
export function isWinningState(heaps: number[], ruleVariant: RuleVariant): boolean {
  const activeHeaps = heaps.filter((h) => h > 0);
  if (activeHeaps.length === 0) return false;

  const heapsGreaterThanOne = activeHeaps.filter((h) => h > 1).length;

  if (ruleVariant === 'misere') {
    if (heapsGreaterThanOne === 0) {
      // All active heaps are of size 1.
      // Next player wins if count is even (leaves 1 stone to opponent, who loses).
      return activeHeaps.length % 2 === 0;
    }
    // With heaps > 1, winning states match normal Nim-sum != 0
    return calculateNimSum(heaps) !== 0;
  }

  // Normal play: Winning iff Nim-sum != 0
  return calculateNimSum(heaps) !== 0;
}

/**
 * Calculates the mathematically optimal move using Bouton's Theorem & Sprague-Grundy theorem.
 */
export function findOptimalMove(
  heaps: number[],
  ruleVariant: RuleVariant
): OptimalMoveResult | null {
  const activeHeapIndices = heaps
    .map((count, index) => ({ count, index }))
    .filter((h) => h.count > 0);

  if (activeHeapIndices.length === 0) return null;

  const nimSum = calculateNimSum(heaps);
  const isWinning = isWinningState(heaps, ruleVariant);

  // Misère endgame special handling:
  // If after the move, at most one heap has size > 1, we must leave an ODD number of size-1 heaps.
  if (ruleVariant === 'misere') {
    const heapsOverOne = activeHeapIndices.filter((h) => h.count > 1);

    // Case: Exactly one heap has size > 1
    if (heapsOverOne.length === 1) {
      const targetHeap = heapsOverOne[0];
      const otherOnesCount = activeHeapIndices.length - 1;

      // We want the total number of heaps of size 1 remaining to be ODD!
      // If otherOnesCount is even, reduce targetHeap to 1 (making total 1s = odd).
      // If otherOnesCount is odd, reduce targetHeap to 0 (leaving otherOnesCount = odd).
      const targetSize = otherOnesCount % 2 === 0 ? 1 : 0;
      const takeCount = targetHeap.count - targetSize;

      return {
        heapIndex: targetHeap.index,
        takeCount,
        targetHeapSize: targetSize,
        nimSum,
        isWinningPosition: true,
        isMisereSpecialCase: true,
        explanation: `[Misère Endgame Rule] Isolated heap of size ${targetHeap.count}. Reduced to ${targetSize} to leave an odd number (${otherOnesCount % 2 === 0 ? otherOnesCount + 1 : otherOnesCount}) of size-1 heaps. Forced opponent loss.`,
      };
    }

    // Case: All heaps are size 1
    if (heapsOverOne.length === 0) {
      // Must take 1 from any heap
      const first = activeHeapIndices[0];
      return {
        heapIndex: first.index,
        takeCount: 1,
        targetHeapSize: 0,
        nimSum,
        isWinningPosition: isWinning,
        isMisereSpecialCase: true,
        explanation: `[Misère Trivial State] Only single-stone heaps remain. Took 1 stone from Heap ${first.index + 1}.`,
      };
    }
  }

  // General Bouton's Theorem:
  // If nimSum === 0, player is in a P-position (losing against optimal play).
  // Make a conservative move (take 1 from the largest heap) and wait for opponent mistake.
  if (nimSum === 0) {
    let largestIndex = activeHeapIndices[0].index;
    let maxVal = heaps[largestIndex];
    for (const h of activeHeapIndices) {
      if (h.count > maxVal) {
        maxVal = h.count;
        largestIndex = h.index;
      }
    }

    return {
      heapIndex: largestIndex,
      takeCount: 1,
      targetHeapSize: heaps[largestIndex] - 1,
      nimSum: 0,
      isWinningPosition: false,
      explanation: `Current state is a P-position (Nim-sum = 0, symmetric balance). No guaranteed winning move exists. Made defensive move: removed 1 stone from Heap ${largestIndex + 1} to wait for opponent error.`,
    };
  }

  // Find most significant bit of nimSum
  const msb = 31 - Math.clz32(nimSum);

  // Find a heap whose msb is 1
  for (const h of activeHeapIndices) {
    if ((h.count & (1 << msb)) !== 0) {
      const targetHeapSize = h.count ^ nimSum;
      if (targetHeapSize < h.count) {
        const takeCount = h.count - targetHeapSize;

        // Check if this move triggers Misère endgame condition
        if (ruleVariant === 'misere') {
          const simulatedHeaps = [...heaps];
          simulatedHeaps[h.index] = targetHeapSize;
          const simulatedOverOne = simulatedHeaps.filter((c) => c > 1).length;
          if (simulatedOverOne <= 1) {
            // Re-evaluate if this gives opponent advantage
            const onesCount = simulatedHeaps.filter((c) => c === 1).length;
            if (simulatedOverOne === 0 && onesCount % 2 === 0) {
              // We left even ones in misere! That's bad. Toggle to leave odd ones instead.
              const altTarget = targetHeapSize === 0 ? 1 : 0;
              if (h.count - altTarget > 0) {
                return {
                  heapIndex: h.index,
                  takeCount: h.count - altTarget,
                  targetHeapSize: altTarget,
                  nimSum,
                  isWinningPosition: true,
                  isMisereSpecialCase: true,
                  explanation: `[Misère Guard] Adjusted move on Heap ${h.index + 1} to leave an odd number of size-1 heaps.`,
                };
              }
            }
          }
        }

        return {
          heapIndex: h.index,
          takeCount,
          targetHeapSize,
          nimSum,
          isWinningPosition: true,
          explanation: `[Bouton Theorem] Nim-sum is ${nimSum} (MSB at bit 2^${msb}=${1 << msb}). Heap ${h.index + 1} (${h.count}) has bit ${msb} set. Reduced from ${h.count} to ${targetHeapSize} (${h.count} ⊕ ${nimSum}), making new Nim-sum = 0 (P-position).`,
        };
      }
    }
  }

  // Fallback (safe guarantee)
  const first = activeHeapIndices[0];
  return {
    heapIndex: first.index,
    takeCount: 1,
    targetHeapSize: first.count - 1,
    nimSum,
    isWinningPosition: isWinning,
    explanation: `Removed 1 stone from Heap ${first.index + 1}.`,
  };
}

/**
 * Minimax algorithm with memoization for game search analysis.
 */
export function minimax(
  heaps: number[],
  isMaximizing: boolean,
  ruleVariant: RuleVariant,
  depth = 0,
  memo = new Map<string, number>()
): number {
  const activeTotal = heaps.reduce((a, b) => a + b, 0);

  // Terminal state: No stones left
  if (activeTotal === 0) {
    if (ruleVariant === 'normal') {
      // The player whose turn it is has NO moves and LOSES.
      // If isMaximizing (AI's turn) has no moves, AI loses (-1).
      // If minimizing (Human's turn) has no moves, Human loses, AI wins (+1).
      return isMaximizing ? -1 : 1;
    } else {
      // Misère: The player who took the last stone lost, so the player who has no moves WINS!
      return isMaximizing ? 1 : -1;
    }
  }

  // State key (sorted positive counts)
  const key = `${[...heaps].sort((a, b) => a - b).join(',')}_${isMaximizing ? 'max' : 'min'}_${ruleVariant}`;
  if (memo.has(key)) {
    return memo.get(key)!;
  }

  if (isMaximizing) {
    let bestScore = -Infinity;
    for (let i = 0; i < heaps.length; i++) {
      if (heaps[i] <= 0) continue;
      for (let take = 1; take <= heaps[i]; take++) {
        const nextHeaps = [...heaps];
        nextHeaps[i] -= take;
        const score = minimax(nextHeaps, false, ruleVariant, depth + 1, memo);
        bestScore = Math.max(bestScore, score);
        if (bestScore === 1) break; // Alpha-beta cutoff equivalent for +1 / -1 games
      }
      if (bestScore === 1) break;
    }
    memo.set(key, bestScore);
    return bestScore;
  } else {
    let bestScore = Infinity;
    for (let i = 0; i < heaps.length; i++) {
      if (heaps[i] <= 0) continue;
      for (let take = 1; take <= heaps[i]; take++) {
        const nextHeaps = [...heaps];
        nextHeaps[i] -= take;
        const score = minimax(nextHeaps, true, ruleVariant, depth + 1, memo);
        bestScore = Math.min(bestScore, score);
        if (bestScore === -1) break;
      }
      if (bestScore === -1) break;
    }
    memo.set(key, bestScore);
    return bestScore;
  }
}

/**
 * Builds an interactive visual Game Search Tree for Minimax inspection.
 */
export function buildMinimaxTree(
  heaps: number[],
  maxDepth = 3,
  ruleVariant: RuleVariant = 'normal'
): GameTreeNode {
  let idCounter = 0;
  const memo = new Map<string, number>();

  function traverse(
    currentHeaps: number[],
    isMax: boolean,
    currentDepth: number,
    lastMove?: { heapIndex: number; count: number }
  ): GameTreeNode {
    const nodeScore = minimax(currentHeaps, isMax, ruleVariant, 0, memo);
    const node: GameTreeNode = {
      id: `node-${idCounter++}`,
      state: [...currentHeaps],
      turn: isMax ? 'max' : 'min',
      score: nodeScore,
      moveMade: lastMove,
      children: [],
      depth: currentDepth,
    };

    const activeTotal = currentHeaps.reduce((a, b) => a + b, 0);
    if (activeTotal === 0 || currentDepth >= maxDepth) {
      return node;
    }

    // Limit branching for clean UI display: explore top valid moves
    for (let i = 0; i < currentHeaps.length; i++) {
      if (currentHeaps[i] <= 0) continue;
      // Explore up to 3 take choices per heap to prevent DOM explosion
      const maxChoices = Math.min(currentHeaps[i], 3);
      for (let take = 1; take <= maxChoices; take++) {
        const nextState = [...currentHeaps];
        nextState[i] -= take;
        const child = traverse(nextState, !isMax, currentDepth + 1, {
          heapIndex: i,
          count: take,
        });
        node.children.push(child);
      }
    }

    return node;
  }

  return traverse(heaps, true, 0);
}

/**
 * Runs automated simulation of N matches from random or winning positions
 * to empirically verify that AI wins 100% of winning states.
 */
export function runAutomatedVerification(
  totalGames = 200,
  ruleVariant: RuleVariant = 'normal'
): SimulationResult {
  const startTime = performance.now();
  let aiWins = 0;
  let humanWins = 0;
  const testCases: SimulationResult['testCases'] = [];

  for (let g = 0; g < totalGames; g++) {
    // Generate random configuration with 2 to 4 heaps of size 1..7
    const heapCount = 2 + Math.floor(Math.random() * 3);
    const heaps: number[] = [];
    for (let h = 0; h < heapCount; h++) {
      heaps.push(1 + Math.floor(Math.random() * 7));
    }

    // Ensure it is an N-position (winning start for first player)
    let isWinning = isWinningState(heaps, ruleVariant);
    if (!isWinning) {
      // Modify last heap slightly to guarantee N-position
      heaps[heaps.length - 1] += 1;
      isWinning = isWinningState(heaps, ruleVariant);
    }

    const currentHeaps = [...heaps];
    let turn: 'ai' | 'opponent' = 'ai'; // AI plays first
    let turnsCount = 0;

    while (currentHeaps.reduce((a, b) => a + b, 0) > 0) {
      turnsCount++;
      if (turn === 'ai') {
        // AI plays optimal move
        const opt = findOptimalMove(currentHeaps, ruleVariant);
        if (opt) {
          currentHeaps[opt.heapIndex] -= opt.takeCount;
        } else {
          break;
        }
        turn = 'opponent';
      } else {
        // Opponent plays a legal random/adversarial move
        const active = currentHeaps
          .map((c, i) => ({ c, i }))
          .filter((x) => x.c > 0);
        if (active.length === 0) break;
        const chosen = active[Math.floor(Math.random() * active.length)];
        const take = 1 + Math.floor(Math.random() * chosen.c);
        currentHeaps[chosen.i] -= take;
        turn = 'ai';
      }
    }

    // Determine winner
    let winner: 'ai' | 'opponent';
    if (ruleVariant === 'normal') {
      // Last mover won. The one whose turn it became had no moves and lost.
      winner = turn === 'opponent' ? 'ai' : 'opponent';
    } else {
      // Misere: Last mover lost.
      winner = turn === 'ai' ? 'ai' : 'opponent';
    }

    if (winner === 'ai') {
      aiWins++;
    } else {
      humanWins++;
    }

    if (g < 20) {
      testCases.push({
        initialHeaps: heaps,
        isWinningStart: isWinning,
        winner: winner === 'ai' ? 'AI (Optimal)' : 'Opponent',
        turns: turnsCount,
      });
    }
  }

  const durationMs = Math.round(performance.now() - startTime);
  const winRate = (aiWins / totalGames) * 100;

  return {
    totalGames,
    aiWins,
    humanWins,
    winRate,
    testCases,
    verdict: winRate === 100 ? 'PASSED' : 'FAILED',
    durationMs,
  };
}
