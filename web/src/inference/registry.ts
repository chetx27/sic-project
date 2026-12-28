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
    scaleDescription: "Independent sigmoid similarity (not a probability distribution)",
    evaluatedOnRepoData: false,
  },
  vit: {
    id: "Xenova/vit-base-patch16-224",
    task: "image-classification",
    label: "ViT-B/16 (ImageNet-1K)",
    approxDownloadMB: 345,
    scoreKind: "probability",
    scaleDescription: "Uncalibrated 1,000-class softmax score",
    evaluatedOnRepoData: false,
  },
  detr: {
    id: "Xenova/detr-resnet-50",
    task: "object-detection",
    label: "DETR-ResNet-50",
    approxDownloadMB: 165,
    scoreKind: "detector_score",
    scaleDescription: "Object detector box score (COCO-80 classes)",
    evaluatedOnRepoData: false,
  },
};

export const CORE_DOMAINS: DomainConfig[] = [
  {
    key: "roads",
    label: "Roads",
    description: "Cracks, Normal_Roads, Potholes (RDD2022 subset; country shortcut risk).",
    prompts: [
      "an asphalt road surface showing cracks, potholes, or pavement",
      "outdoor street pavement condition",
    ],
    classes: ["Cracks", "Normal_Roads", "Potholes"],
    sampleUrl: "/samples/roads_pothole.jpg",
  },
  {
    key: "crops",
    label: "Crops",
    description: "Diseased, Healthy (PlantVillage subset; species shortcut risk).",
    prompts: [
      "a close-up of a plant leaf showing spots, blight, or healthy green foliage",
      "agricultural crop leaf condition",
    ],
    classes: ["Diseased", "Healthy"],
    sampleUrl: "/samples/crops_diseased.jpg",
  },
  {
    key: "fruits",
    label: "Fruits",
    description: "Apple, Banana, Mango, Orange (75.2% 100×100 cut-outs).",
    prompts: [
      "fresh fruit on a plain or natural surface",
      "ripe edible orchard fruit close-up",
    ],
    classes: ["Apple", "Banana", "Mango", "Orange"],
    sampleUrl: "/samples/fruits_apple.jpg",
  },
  {
    key: "animals",
    label: "Animals",
    description: "10 species (Animals-10 subset; per-image rights unverified).",
    prompts: [
      "an animal, mammal, bird, butterfly, or spider",
      "wildlife or domestic animal photograph",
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
  "a screenshot of software, webpage, UI, chart, or text document",
  "a human portrait or selfie",
  "a vehicle interior, laptop, phone, or electronic gadget",
  "indoor room furniture, buildings, or architecture",
  "a cooked meal, dish, or beverage",
];
