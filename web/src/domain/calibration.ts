import type { PredictionState } from "./types";

export function softmax(logits: number[], temperature = 1): number[] {
  if (temperature <= 0) throw new Error("Temperature must be positive.");
  const scaled = logits.map((v) => v / temperature);
  const maxVal = Math.max(...scaled);
  const exps = scaled.map((v) => Math.exp(v - maxVal));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
}

/**
 * Pure routing abstention rule operating strictly on SigLIP sigmoid similarities.
 * Never mixes scales with ViT softmax outputs.
 */
export function decideRoutingState(params: {
  domainScores: Record<string, number>;
  outsideScore: number;
  minSimilarity: number;
  minMargin: number;
}): {
  category: string;
  score: number;
  margin: number;
  state: PredictionState;
  rejectionReason?: string;
} {
  const ranked = Object.entries(params.domainScores).sort((a, b) => b[1] - a[1]);
  if (ranked.length === 0) {
    return {
      category: "outside_domain",
      score: 0,
      margin: 0,
      state: "outside_domain",
      rejectionReason: "No domains are configured.",
    };
  }

  const [bestCat, bestScore] = ranked[0];
  const secondScore = ranked[1]?.[1] ?? 0;
  const margin = Number((bestScore - secondScore).toFixed(4));

  if (params.outsideScore >= bestScore) {
    return {
      category: "outside_domain",
      score: Number(bestScore.toFixed(4)),
      margin,
      state: "outside_domain",
      rejectionReason:
        "This does not look like a road, crop, fruit, or animal.",
    };
  }

  if (bestScore < params.minSimilarity) {
    return {
      category: "outside_domain",
      score: Number(bestScore.toFixed(4)),
      margin,
      state: "outside_domain",
      rejectionReason: `Best match (${bestCat}: ${bestScore.toFixed(3)}) is below similarity threshold ${params.minSimilarity.toFixed(2)}.`,
    };
  }

  if (ranked.length > 1 && margin < params.minMargin) {
    const secondCat = ranked[1][0];
    return {
      category: bestCat,
      score: Number(bestScore.toFixed(4)),
      margin,
      state: "unsure",
      rejectionReason: `Unsure between ${bestCat} (${bestScore.toFixed(3)}) and ${secondCat} (${secondScore.toFixed(3)}). Margin ${margin.toFixed(3)} is below ${params.minMargin.toFixed(2)}.`,
    };
  }

  return {
    category: bestCat,
    score: Number(bestScore.toFixed(4)),
    margin,
    state: "accepted",
  };
}

export function classifyWithThreshold(
  score: number,
  currentState: PredictionState,
  threshold: number
): PredictionState {
  if (currentState === "outside_domain" || currentState === "failed") return currentState;
  return score >= threshold ? "accepted" : "unsure";
}

export function computeRiskCoverage(
  items: Array<{ score: number; isCorrect: boolean }>,
  steps = 21
): Array<{ threshold: number; coverage: number; errorRate: number; count: number }> {
  const n = Math.max(1, items.length);
  const out = [];
  for (let i = 0; i < steps; i++) {
    const threshold = Number((i / (steps - 1)).toFixed(2));
    const covered = items.filter((it) => it.score >= threshold);
    const errors = covered.filter((it) => !it.isCorrect).length;
    out.push({
      threshold,
      coverage: Number((covered.length / n).toFixed(4)),
      errorRate: covered.length > 0 ? Number((errors / covered.length).toFixed(4)) : 0,
      count: covered.length,
    });
  }
  return out;
}
