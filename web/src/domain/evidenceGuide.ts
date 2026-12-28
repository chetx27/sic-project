import type { PixelStats } from "./pixelStats";
import type { ShortcutBaselines } from "./schemas";
import type { PrintRecord } from "./types";

export interface GuideAnswer {
  id: string;
  question: string;
  keywords: string[];
  summary: string;
  detail: string;
  source: string;
}

export function buildEvidenceGuide(
  print: PrintRecord | null,
  pixels: PixelStats | null,
  baselines: ShortcutBaselines | null
): GuideAnswer[] {
  const answers: GuideAnswer[] = [];

  // 1. State / abstention explanation
  if (!print || print.state === "idle") {
    answers.push({
      id: "decision",
      question: "Why was this image accepted or flagged?",
      keywords: ["why", "accept", "unsure", "reject", "flag", "state", "decision", "abstain"],
      summary: "Inspection has not run on this plate yet.",
      detail:
        "Click Run inspection or drop your own image to execute SigLIP-B/16 domain routing, ViT-B/16 ImageNet-1K classification, and DETR-ResNet-50 detection locally inside a Web Worker.",
      source: "Active print state",
    });
  } else if (print.state === "failed") {
    answers.push({
      id: "decision",
      question: "Why was this image accepted or flagged?",
      keywords: ["why", "accept", "fail", "error", "state", "decision"],
      summary: "Inference failed and returned no label.",
      detail: print.errorMessage ?? "The worker reported an error before finishing all models.",
      source: "Worker error message",
    });
  } else if (print.routing) {
    const r = print.routing;
    answers.push({
      id: "decision",
      question: "Why was this image accepted or flagged?",
      keywords: ["why", "accept", "unsure", "outside", "reject", "flag", "margin", "threshold", "abstain"],
      summary: `State: ${r.state.replaceAll("_", " ")}. Top domain: ${r.category} (similarity ${r.score.toFixed(3)}, margin ${r.margin.toFixed(3)}).`,
      detail:
        r.rejectionReason ??
        `SigLIP similarity cleared the minimum threshold and beat the runner-up domain prompt by margin ${r.margin.toFixed(3)}. Outside-domain max prompt score was ${r.outsideScore.toFixed(3)}. Remember that this is an independent sigmoid similarity, not a calibrated probability.`,
      source: `${r.modelId} · ${r.backend} · ${r.latencyMs} ms (${r.coldRun ? "cold" : "warm"})`,
    });
  }

  // 2. Model agreement (never comparing numeric scales)
  if (print?.domainOutput && print.vitOutput) {
    const sLabel = print.domainOutput.label.replaceAll("_", " ");
    const vLabel = print.vitOutput.label;
    const dLabel = print.detrOutput?.boxes?.[0]?.label ?? "none above 0.50";
    answers.push({
      id: "agreement",
      question: "Do SigLIP and ViT point to the same subject?",
      keywords: ["agree", "disagree", "vit", "siglip", "detr", "model", "compare", "lineup"],
      summary: `SigLIP: "${sLabel}" · ViT-1K: "${vLabel}" · DETR top box: "${dLabel}".`,
      detail:
        "Aperture never averages or subtracts SigLIP sigmoid similarities against ViT softmax probabilities because their scales mean different things. Compare the semantic labels side by side in Lineup and check DETR boxes to see whether multiple objects are present.",
      source: "Separated model outputs",
    });
  } else {
    answers.push({
      id: "agreement",
      question: "Do SigLIP and ViT point to the same subject?",
      keywords: ["agree", "disagree", "vit", "siglip", "detr", "model", "compare"],
      summary: "Run inspection first to compare SigLIP, ViT-1K, and DETR outputs.",
      detail:
        "Each model produces a different score type: sigmoid similarity (SigLIP), 1,000-class softmax probability (ViT), and COCO-80 detector score (DETR).",
      source: "Model registry",
    });
  }

  // 3. Dataset shortcuts for this domain
  const domainKey = print?.routing?.category ?? "roads";
  const dStats = baselines?.domains[domainKey];
  if (dStats) {
    answers.push({
      id: "shortcuts",
      question: `What dataset shortcuts affect ${domainKey}?`,
      keywords: ["shortcut", "bias", "dataset", "country", "species", "colour", "color", "size", "trust", "leak"],
      summary: `Chance ${(dStats.chance_accuracy * 100).toFixed(1)}% · Metadata ${(dStats.metadata_only.accuracy * 100).toFixed(1)}% · Image size ${(dStats.image_size_only.accuracy * 100).toFixed(1)}% · Mean RGB ${(dStats.mean_rgb_only.accuracy * 100).toFixed(1)}%.`,
      detail:
        domainKey === "roads"
          ? "In the RDD2022 subset, Normal_Roads comes only from Czech, India, Japan, and Norway, while United_States and China folders contain zero Normal_Roads. Leave-one-country-out majority accuracy is 0.0% on China_Drone, China_MotorBike, and United_States."
          : domainKey === "crops"
          ? "PlantVillage uses studio lab backgrounds, and several species appear in only one condition (in-sample species correlation is 72.0%). Mean RGB alone achieves 71.0% on the group test split."
          : domainKey === "fruits"
          ? "1,503 of 1,999 images are 100×100 cut-outs (Mango is 100% 100×100). Mean RGB alone hits 75.4% on the group test split. The 496 non-100×100 images have unverified source licences."
          : "Animals-10 mixes Bing OIP-* thumbnails and numeric IDs (Cat has 0/500 OIP-*; six classes have 500/500). Per-image rights remain unverified.",
      source: `web/public/metrics/shortcut_baselines.json (${baselines!.manifest_sha256.slice(0, 10)})`,
    });
  }

  // 4. Pixel telemetry
  if (pixels) {
    const lowLight = pixels.meanLuminance < 70;
    const flatContrast = pixels.rmsContrast < 35;
    answers.push({
      id: "pixels",
      question: "What do the measured image pixels tell us?",
      keywords: ["pixel", "resolution", "size", "light", "bright", "contrast", "colour", "color", "histogram"],
      summary: `${pixels.width}×${pixels.height} (${pixels.megapixels} MP, ${pixels.aspectRatio} ${pixels.orientation}) · luminance ${pixels.meanLuminance}/255 · contrast ${pixels.rmsContrast}.`,
      detail:
        lowLight
          ? "This image is relatively dark (mean luminance < 70/255). Test exposure sensitivity with the brightness dial in Loupe."
          : flatContrast
          ? "RMS contrast is low (< 35), which can flatten subtle texture cues such as hairline cracks or leaf lesions."
          : `Mean RGB is (${pixels.meanR}, ${pixels.meanG}, ${pixels.meanB}). Check whether the subject fills the frame clearly and test blur/JPEG compression in Loupe.`,
      source: "Live canvas pixel computation",
    });
  }

  // 5. Occlusion map guidance
  answers.push({
    id: "occlusion",
    question: "How do I verify where the answer came from?",
    keywords: ["where", "why", "occlusion", "map", "heatmap", "attention", "explain", "brush", "loupe"],
    summary: "Run the progressive 4×4 occlusion map or paint directly with the occlusion brush in Loupe.",
    detail:
      "Aperture does not use Sobel edge filters or fake attention heatmaps. Clicking Occlusion map masks 16 regions in a Web Worker using neutral grey (#303030) and re-runs the real classifier, plotting the exact score drop in a warm-neutral ramp.",
    source: "worker.ts occlusion mode",
  });

  // 6. Scale honesty & hosting / LLM agent
  answers.push({
    id: "scale",
    question: "Why does similarity differ from probability?",
    keywords: ["similarity", "probability", "confidence", "sigmoid", "softmax", "score", "percent"],
    summary: "Sigmoid scores are independent matches per prompt; softmax probabilities sum to 1 across classes.",
    detail:
      "SigLIP-B/16 evaluates each prompt separately with a sigmoid, so two prompts can both score high or low. ViT-B/16 forces 1,000 ImageNet classes to sum to 100% via softmax. Neither is temperature-calibrated on Aperture's four domains yet.",
    source: "MODEL_CARD.md",
  });

  answers.push({
    id: "hosting",
    question: "How do I host Aperture or plug in an LLM agent later?",
    keywords: ["host", "deploy", "vercel", "cloudflare", "netlify", "docker", "agent", "llm", "api", "key"],
    summary: "Zero backend required: deploy web/ directly on Vercel, or add output: 'export' for static hosts.",
    detail:
      "Set Root Directory to web on Vercel with `npm run build` (uses webpack). Images never leave the browser. To add a conversational LLM agent later without exposing secrets, attach a single serverless route (Vercel Function or Cloudflare Worker) that receives the structured PrintRecord JSON and calls your model API key server-side.",
    source: "Hosting & architecture guide",
  });

  return answers;
}
