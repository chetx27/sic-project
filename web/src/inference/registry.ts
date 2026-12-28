import type { DomainConfig, ScoreKind } from "@/domain/types";

export interface ModelSpec {
  id: string;
  task: "zero-shot-image-classification" | "image-classification" | "object-detection";
  label: string;
  approxDownloadMB: number;
  scoreKind: ScoreKind;
  scaleDescription: string;
  evaluatedOnRepoData: boolean;
}

export const MODEL_SPECS: Record<"siglip" | "vit" | "detr", ModelSpec> = {
  siglip: {
    id: "Xenova/siglip-base-patch16-224",
    task: "zero-shot-image-classification",
    label: "SigLIP-B/16",
    approxDownloadMB: 375,
    scoreKind: "similarity",
    scaleDescription: "Independent sigmoid similarity (raw logit + learned negative bias)",
    evaluatedOnRepoData: false,
  },
  vit: {
    id: "Xenova/vit-base-patch16-224",
    task: "image-classification",
    label: "ViT-B/16 (ImageNet-1K)",
    approxDownloadMB: 345,
    scoreKind: "probability",
    scaleDescription: "Uncalibrated 1,000-class softmax score (excludes some classes such as mango)",
    evaluatedOnRepoData: false,
  },
  detr: {
    id: "Xenova/detr-resnet-50",
    task: "object-detection",
    label: "DETR-ResNet-50",
    approxDownloadMB: 165,
    scoreKind: "detector_score",
    scaleDescription: "Object detector box score (COCO-80 classes; excludes mango and crop diseases)",
    evaluatedOnRepoData: false,
  },
};

export const CORE_DOMAINS: DomainConfig[] = [
  {
    key: "roads",
    label: "Roads",
    description: "Cracks, Normal_Roads, Potholes (RDD2022 subset; country shortcut risk).",
    prompts: [
      "a photo of cracks in an asphalt road",
      "a photo of a pothole in a road",
      "a photo of a clean normal paved road",
    ],
    classes: ["Cracks", "Normal_Roads", "Potholes"],
    sampleUrl: "/samples/roads_pothole.jpg",
  },
  {
    key: "crops",
    label: "Crops",
    description: "Diseased, Healthy (PlantVillage subset; species shortcut risk).",
    prompts: [
      "a photo of a diseased plant leaf with spots or blight",
      "a photo of a healthy green plant leaf",
      "a close-up photo of a crop leaf",
    ],
    classes: ["Diseased", "Healthy"],
    sampleUrl: "/samples/crops_diseased.jpg",
  },
  {
    key: "fruits",
    label: "Fruits",
    description: "Apple, Banana, Mango, Orange (75.2% 100×100 cut-outs).",
    prompts: [
      "a photo of a mango",
      "a photo of an apple",
      "a photo of a banana",
      "a photo of an orange",
      "a photo of fresh fruit",
    ],
    classes: ["Apple", "Banana", "Mango", "Orange"],
    sampleUrl: "/samples/fruits_apple.jpg",
  },
  {
    key: "animals",
    label: "Animals",
    description: "10 species (Animals-10 subset; per-image rights unverified).",
    prompts: [
      "a photo of a dog",
      "a photo of a cat",
      "a photo of a horse",
      "a photo of a cow",
      "a photo of a sheep",
      "a photo of an elephant",
      "a photo of a butterfly",
      "a photo of a chicken",
      "a photo of a spider",
      "a photo of a squirrel",
    ],
    classes: [
      "Butterfly",
      "Cat",
      "Chicken",
      "Cow",
      "Dog",
      "Elephant",
      "Horse",
      "Sheep",
      "Spider",
      "Squirrel",
    ],
    sampleUrl: "/samples/animals_dog.jpg",
  },
];

export const OUTSIDE_DOMAIN_PROMPTS: string[] = [
  "a photo of a computer screenshot, webpage, or text document",
  "a photo of a human face portrait or selfie",
  "a photo of a laptop, smartphone, or electronic gadget",
  "a photo of indoor room furniture or building interior",
  "a photo of a cooked meal, dish, or drink",
];

export function classPreviewUrl(domainKey: string, label: string): string | null {
  const core = CORE_DOMAINS.find((d) => d.key === domainKey);
  if (!core || !core.classes.includes(label)) return null;
  return `/classes/${domainKey}/${label}.jpg`;
}
