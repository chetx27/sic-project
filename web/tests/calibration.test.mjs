import assert from "node:assert/strict";
import { test } from "node:test";

// Mirrors web/src/domain/calibration.ts pure logic for dependency-free Node CI.
function softmax(logits, temperature = 1) {
  const scaled = logits.map((v) => v / temperature);
  const m = Math.max(...scaled);
  const exps = scaled.map((v) => Math.exp(v - m));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
}

function decideRoutingState({ domainScores, outsideScore, minSimilarity, minMargin }) {
  const ranked = Object.entries(domainScores).sort((a, b) => b[1] - a[1]);
  const [bestCat, bestScore] = ranked[0];
  const secondScore = ranked[1]?.[1] ?? 0;
  const margin = Number((bestScore - secondScore).toFixed(4));
  if (outsideScore >= bestScore) return { category: "outside_domain", state: "outside_domain", margin };
  if (bestScore < minSimilarity) return { category: "outside_domain", state: "outside_domain", margin };
  if (ranked.length > 1 && margin < minMargin) return { category: bestCat, state: "unsure", margin };
  return { category: bestCat, state: "accepted", margin };
}

test("softmax sums to 1 and respects temperature", () => {
  const p1 = softmax([2, 1, 0], 1);
  const p2 = softmax([2, 1, 0], 2);
  assert.ok(Math.abs(p1.reduce((a, b) => a + b, 0) - 1) < 1e-9);
  assert.ok(p2[0] < p1[0]);
});

test("routing enforces outside-domain, threshold, and margin rules", () => {
  assert.equal(
    decideRoutingState({ domainScores: { roads: 0.72, crops: 0.2 }, outsideScore: 0.1, minSimilarity: 0.2, minMargin: 0.05 }).state,
    "accepted"
  );
  assert.equal(
    decideRoutingState({ domainScores: { roads: 0.4, crops: 0.38 }, outsideScore: 0.1, minSimilarity: 0.2, minMargin: 0.05 }).state,
    "unsure"
  );
  assert.equal(
    decideRoutingState({ domainScores: { roads: 0.35, crops: 0.1 }, outsideScore: 0.5, minSimilarity: 0.2, minMargin: 0.05 }).state,
    "outside_domain"
  );
  assert.equal(
    decideRoutingState({ domainScores: { roads: 0.12, crops: 0.05 }, outsideScore: 0.01, minSimilarity: 0.2, minMargin: 0.05 }).state,
    "outside_domain"
  );
});
