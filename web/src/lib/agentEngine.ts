import type {
  AgentReport,
  AppSettings,
  DetectedObject,
  InferenceEngineResult,
  RoutingResult,
} from "./types";

interface SpecialistContext {
  routing: RoutingResult;
  primary: InferenceEngineResult;
  detections?: DetectedObject[];
  caption?: string;
  imageDataUrl?: string;
}

const FRUIT_FACTS: Record<string, { storage: string; nutrition: string; window: string }> = {
  strawberry: {
    storage: "Keep unwashed in a breathable container lined with paper towel at 0–2 °C. Wash right before eating.",
    nutrition: "~32 kcal, 7.7 g carbs, 2 g fiber, 59 mg vitamin C (~65% DV) per 100 g.",
    window: "3–5 days chilled",
  },
  raspberry: {
    storage: "Extremely delicate — refrigerate unwashed in a single layer at 0–2 °C.",
    nutrition: "~52 kcal, 6.5 g fiber, manganese & vitamin C per 100 g.",
    window: "2–3 days chilled",
  },
  blueberry: {
    storage: "Refrigerate dry and unwashed in original vented clamshell.",
    nutrition: "~57 kcal, anthocyanin antioxidants, vitamin K & C per 100 g.",
    window: "7–10 days chilled",
  },
  apple: {
    storage: "Refrigerate at 0–4 °C in the crisper drawer away from soft greens.",
    nutrition: "~52 kcal, 14 g carbs, 2.4 g fiber, polyphenols per 100 g.",
    window: "4–6 weeks chilled",
  },
  banana: {
    storage: "Ripen at room temperature; refrigerate only once fully ripe to slow sugar conversion.",
    nutrition: "~89 kcal, 23 g carbs, 358 mg potassium, vitamin B6 per 100 g.",
    window: "3–7 days",
  },
  mango: {
    storage: "Ripen on counter until gently yielding; chill once ripe.",
    nutrition: "~60 kcal, rich in vitamins A & C and folate per 100 g.",
    window: "3–5 days ripe",
  },
  orange: {
    storage: "Store cool and ventilated or refrigerated in a mesh bag.",
    nutrition: "~47 kcal, ~53 mg vitamin C, hydrating citrus flavonoids per 100 g.",
    window: "2–4 weeks",
  },
  lemon: {
    storage: "Seal in a bag in the refrigerator to prevent rind drying.",
    nutrition: "~29 kcal, ~53 mg vitamin C, high citric acid per 100 g.",
    window: "3–4 weeks chilled",
  },
  pineapple: {
    storage: "Keep whole at cool room temp briefly; refrigerate cut chunks in an airtight box.",
    nutrition: "~50 kcal, bromelain enzyme, ~48 mg vitamin C per 100 g.",
    window: "3–5 days cut",
  },
  watermelon: {
    storage: "Whole at cool room temp; tightly cover cut melon and refrigerate.",
    nutrition: "~30 kcal, 92% water, lycopene & citrulline per 100 g.",
    window: "3–4 days cut",
  },
  avocado: {
    storage: "Ripen at room temp; refrigerate once slightly soft to hold peak ripeness.",
    nutrition: "~160 kcal, 15 g healthy fats, 7 g fiber, potassium per 100 g.",
    window: "2–4 days ripe",
  },
  grape: {
    storage: "Refrigerate unwashed in perforated bag in coldest drawer.",
    nutrition: "~69 kcal, resveratrol, vitamin K & hydration per 100 g.",
    window: "1–2 weeks chilled",
  },
  cherry: {
    storage: "Refrigerate unwashed with stems attached to lock in moisture.",
    nutrition: "~63 kcal, anthocyanins, potassium & melatonin per 100 g.",
    window: "4–7 days chilled",
  },
  kiwi: {
    storage: "Ripen at room temp; chill ripe fruit away from apples if slowing softening.",
    nutrition: "~61 kcal, ~93 mg vitamin C, vitamin K & fiber per 100 g.",
    window: "1–2 weeks chilled",
  },
  pomegranate: {
    storage: "Store whole in a cool dry spot or refrigerate for longest life.",
    nutrition: "~83 kcal, punicalagins, vitamin K & folate per 100 g.",
    window: "1–2 months chilled",
  },
  peach: {
    storage: "Ripen stem-down at room temp; chill once fragrant and yielding.",
    nutrition: "~39 kcal, vitamins A & C, gentle soluble fiber per 100 g.",
    window: "3–5 days ripe",
  },
  pear: {
    storage: "Pears ripen off the tree at room temp; refrigerate when neck yields gently.",
    nutrition: "~57 kcal, 3.1 g fiber, copper & vitamin C per 100 g.",
    window: "3–5 days ripe",
  },
};

export function buildLocalSpecialistReport(ctx: SpecialistContext): AgentReport {
  const domain = ctx.routing.category;
  const label = ctx.primary.label;
  const lower = label.toLowerCase();
  const confPct = `${(ctx.primary.confidence * 100).toFixed(1)}%`;
  const boxCount = ctx.detections?.length ?? 0;

  if (domain === "roads") {
    const isPothole = lower.includes("pothole");
    const isFlood = lower.includes("flood");
    const isCrack = lower.includes("crack");
    const isNormal = lower.includes("normal");
    const severity = isPothole || isFlood ? "High" : isCrack ? "Moderate" : isNormal ? "Healthy" : "Moderate";
    const method = isPothole
      ? "Full-depth hot-mix asphalt patch (saw-cut, tack coat, compact)"
      : isFlood
      ? "Inspect storm drain blockage and post water-depth warning"
      : isCrack
      ? "Clean debris and seal with rubberized asphalt crack sealant"
      : isNormal
      ? "Routine baseline logging only"
      : "Field inspection to verify hazard clearance";

    return {
      agentName: "Road Inspector",
      domain: "roads",
      severity,
      summary: isPothole
        ? `Pothole pavement defect detected (${confPct}). Prioritize patching to prevent tire hazards and sub-base water erosion.`
        : isFlood
        ? `Standing water or flooded roadway detected (${confPct}). Potential hydroplaning and drainage blockage risk.`
        : isCrack
        ? `Surface cracking identified (${confPct}). Early sealing helps prevent expansion into potholes.`
        : isNormal
        ? `Clear, intact pavement detected (${confPct}).`
        : `${label.replaceAll("_", " ")} detected on roadway (${confPct}).`,
      findings: [
        `Condition: ${label.replaceAll("_", " ")} (${confPct})`,
        `Localized regions: ${boxCount}`,
        ...(ctx.caption ? [`Scene: ${ctx.caption}`] : []),
      ],
      recommendations: [
        method + ".",
        isNormal
          ? "Re-scan periodically to track surface wear."
          : "Photograph from 2 m back with a lane line or scale marker to estimate repair area.",
      ],
      structuredFields: {
        Condition: label.replaceAll("_", " "),
        Priority: severity === "High" ? "P1 (Urgent)" : severity === "Moderate" ? "P2 (Scheduled)" : "P4 (Routine)",
        Action: isNormal ? "Monitor" : isPothole ? "Patch" : isCrack ? "Seal" : "Inspect",
        Confidence: confPct,
      },
      followUpSuggestions: [
        "Draft an inspection ticket",
        "Estimate repair checklist",
      ],
      generatedBy: "local-specialist",
    };
  }

  if (domain === "crops") {
    const healthy = lower.includes("healthy");
    return {
      agentName: "Crop Health Advisor",
      domain: "crops",
      severity: healthy ? "Healthy" : "High",
      summary: healthy
        ? `Healthy green foliage detected (${confPct}) with no obvious lesion or mildew cues.`
        : `${label} symptoms detected (${confPct}). Isolate affected leaves and verify underside growth before treating.`,
      findings: [
        `Assessment: ${label} (${confPct})`,
        ...(ctx.caption ? [`Scene: ${ctx.caption}`] : []),
      ],
      recommendations: healthy
        ? [
            "Maintain consistent soil-line watering and balanced nutrients.",
            "Continue weekly scouting, especially after humid weather.",
          ]
        : [
            "Prune severely affected foliage with sanitized shears to curb spread.",
            "Water at the soil line in the morning to keep leaf surfaces dry.",
            "Confirm exact plant species before applying copper fungicide, neem oil, or sulfur treatments.",
          ],
      structuredFields: {
        Status: label,
        Urgency: healthy ? "Routine" : "24–72 h review",
        Confidence: confPct,
        Regions: String(boxCount),
      },
      followUpSuggestions: [
        "Organic treatment options",
        "7-day recovery checklist",
      ],
      generatedBy: "local-specialist",
    };
  }

  if (domain === "fruits") {
    const factKey = Object.keys(FRUIT_FACTS).find((k) => lower.includes(k));
    const fact = factKey ? FRUIT_FACTS[factKey] : null;
    return {
      agentName: "Produce Notes",
      domain: "fruits",
      severity: "Info",
      summary: `Identified as ${label} (${confPct}).${fact ? ` ${fact.nutrition}` : ""}`,
      findings: [
        `Variety: ${label} (${confPct})`,
        ...(ctx.caption ? [`Scene: ${ctx.caption}`] : []),
        `Detected regions: ${boxCount}`,
      ],
      recommendations: [
        fact?.storage ?? "Keep cool, dry, and ventilated; rinse gently before eating.",
        "Check stem and skin for soft bruises, pitting, or surface mold before storing with other fruit.",
      ],
      structuredFields: {
        Produce: label,
        Confidence: confPct,
        ShelfLife: fact?.window ?? "3–7 days typical",
        Objects: String(boxCount),
      },
      followUpSuggestions: [
        "Nutrition breakdown",
        "Best storage tips",
      ],
      generatedBy: "local-specialist",
    };
  }

  if (domain === "animals") {
    const caution = ["spider", "snake", "scorpion", "lion", "tiger", "bear", "wolf", "shark", "elephant"].some((k) =>
      lower.includes(k)
    );
    return {
      agentName: "Species Notes",
      domain: "animals",
      severity: caution ? "Moderate" : "Info",
      summary: `Identified as ${label} (${confPct}). ${
        caution
          ? "Observe from a safe distance and avoid handling or approaching."
          : "Fine-grained classification cross-checked across 1,000+ categories."
      }`,
      findings: [
        `Label: ${label} (${confPct})`,
        ...(ctx.caption ? [`Scene: ${ctx.caption}`] : []),
      ],
      recommendations: [
        caution
          ? "Maintain generous clearance and do not provoke or feed."
          : "Respect animal space; keep pets leashed around unfamiliar wildlife.",
      ],
      structuredFields: {
        Subject: label,
        Safety: caution ? "Keep distance" : "Standard",
        Confidence: confPct,
        Objects: String(boxCount),
      },
      followUpSuggestions: [
        "Safety guidance",
        "Compare with alternate models",
      ],
      generatedBy: "local-specialist",
    };
  }

  // Open-world fallback (Food, Vehicles, Electronics, Architecture, Nature, Objects, People, Documents)
  return {
    agentName: "Scene Notes",
    domain,
    severity: "Info",
    summary: `Identified as ${label} (${confPct}) within ${domain}.${ctx.caption ? ` ${ctx.caption}.` : ""}`,
    findings: [
      `Primary label: ${label} (${confPct})`,
      `Category: ${domain}`,
      `Objects detected: ${boxCount}`,
    ],
    recommendations: [
      "Open Compare to inspect predictions across ViT-1K, CLIP, DETR, and Scene Captioning side by side.",
      "Add an optional API key in Settings (Gemini, Hugging Face, Groq, or OpenAI) for deep conversational Q&A.",
    ],
    structuredFields: {
      Subject: label,
      Category: domain,
      Confidence: confPct,
      Objects: String(boxCount),
    },
    followUpSuggestions: [
      "What else was detected?",
      "Why was this label chosen?",
    ],
    generatedBy: "local-specialist",
  };
}

import { loadHistory } from "./storage";

export function answerLocalFollowUp(question: string, ctx: SpecialistContext, report: AgentReport): string {
  const q = question.toLowerCase();
  const label = ctx.primary.label;
  const domain = ctx.routing.category;

  if (q.includes("archive") || q.includes("history") || q.includes("how many") || q.includes("recent")) {
    const scans = loadHistory();
    if (scans.length === 0) return "Your archive is empty right now — analyzed images save here automatically.";
    const counts: Record<string, number> = {};
    for (const s of scans) {
      counts[s.routing.category] = (counts[s.routing.category] ?? 0) + 1;
    }
    const breakdown = Object.entries(counts)
      .map(([k, v]) => `${k}: ${v}`)
      .join(", ");
    const latest = scans
      .slice(0, 3)
      .map((s) => `${s.primaryResult.label.replaceAll("_", " ")} (${Math.round(s.primaryResult.confidence * 100)}%)`)
      .join(", ");
    return `You have ${scans.length} saved scan(s) (${breakdown}). Most recent: ${latest}.`;
  }

  if (q.includes("ticket") || q.includes("draft") || q.includes("checklist")) {
    return [
      `Inspection Summary — ${domain.toUpperCase()}`,
      `Subject: ${label} (${(ctx.primary.confidence * 100).toFixed(1)}%)`,
      `Priority: ${report.structuredFields.Priority ?? report.severity ?? "Standard"}`,
      `Action: ${report.recommendations[0]}`,
      ctx.caption ? `Scene: ${ctx.caption}` : "",
    ]
      .filter(Boolean)
      .join("\n");
  }
  if (q.includes("nutrition") || q.includes("storage")) {
    const key = Object.keys(FRUIT_FACTS).find((k) => label.toLowerCase().includes(k));
    if (key) {
      return `${label}: ${FRUIT_FACTS[key].nutrition} Storage: ${FRUIT_FACTS[key].storage}`;
    }
    return report.recommendations.join(" ");
  }
  if (q.includes("organic") || q.includes("treatment") || q.includes("recovery")) {
    return "Start with sanitation and moisture control: prune damaged leaves, water at the soil line in the morning, improve airflow, and confirm exact host species before applying neem oil or copper fungicide.";
  }
  if (q.includes("detect") || q.includes("object") || q.includes("else")) {
    if (!ctx.detections?.length) return "No additional bounding boxes met the detection threshold.";
    return `Detected ${ctx.detections.length} region(s): ${ctx.detections
      .map((d) => `${d.label} (${Math.round(d.score * 100)}%)`)
      .join(", ")}.`;
  }
  return `${report.summary} ${report.recommendations[0] ?? ""}`.trim();
}

export async function askAgentLLM(
  question: string,
  ctx: SpecialistContext,
  report: AgentReport,
  settings: AppSettings
): Promise<{ reply: string; usedLiveLLM: boolean; model?: string }> {
  if (settings.llmProvider === "local" || !settings.llmApiKey.trim()) {
    return { reply: answerLocalFollowUp(question, ctx, report), usedLiveLLM: false };
  }
  try {
    const res = await fetch("/api/agent", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        provider: settings.llmProvider,
        apiKey: settings.llmApiKey.trim(),
        model: settings.llmModel.trim() || undefined,
        question,
        imageDataUrl: ctx.imageDataUrl,
        scanContext: {
          domain: ctx.routing.category,
          predictedClass: ctx.primary.label,
          confidence: ctx.primary.confidence,
          topK: ctx.primary.topK,
          caption: ctx.caption,
          detections: ctx.detections?.slice(0, 8),
          summary: report.summary,
        },
      }),
    });
    if (!res.ok) {
      return { reply: answerLocalFollowUp(question, ctx, report), usedLiveLLM: false };
    }
    const data = (await res.json()) as { reply: string; model?: string };
    return { reply: data.reply, usedLiveLLM: true, model: data.model };
  } catch {
    return { reply: answerLocalFollowUp(question, ctx, report), usedLiveLLM: false };
  }
}

export function formatReportMarkdown(
  fileName: string,
  routing: RoutingResult,
  primary: InferenceEngineResult,
  report: AgentReport
): string {
  const fields = Object.entries(report.structuredFields)
    .map(([k, v]) => `| ${k} | ${v} |`)
    .join("\n");
  return `# Aperture Report

- **File:** ${fileName}
- **Category:** ${routing.category}
- **Prediction:** ${primary.label} (${(primary.confidence * 100).toFixed(1)}%)
- **Model:** ${primary.modelId} (${primary.latencyMs} ms)

## Summary
${report.summary}

## Recommendations
${report.recommendations.map((r, i) => `${i + 1}. ${r}`).join("\n")}

| Field | Value |
|---|---|
${fields}
`;
}
