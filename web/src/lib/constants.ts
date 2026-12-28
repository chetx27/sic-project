import type { AppSettings, DomainConfig } from "./types";

// Core dataset domains. Prompt labels align with the 19 classes present in
// dataset/raw/ for reproducible evaluation; zero-shot custom domains stay
// explicitly marked experimental and unevaluated.
export const DEFAULT_DOMAINS: DomainConfig[] = [
  {
    key: "roads",
    label: "Roads",
    description: "Asphalt surface condition: cracks, normal roads, potholes.",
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
    description: "Plant leaf health: diseased or healthy.",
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
    description: "Common orchard fruits (4 dataset classes).",
    prompts: [
      "fresh fruit or berries on a plain or natural surface",
      "ripe edible fruit close-up",
    ],
    classes: ["Apple", "Banana", "Mango", "Orange"],
    sampleUrl: "/samples/fruits_apple.jpg",
  },
  {
    key: "animals",
    label: "Animals",
    description: "Ten species from the dataset.",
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

// Distractor prompts used to detect inputs outside the four core domains.
export const OUTSIDE_DOMAIN_PROMPTS: string[] = [
  "a screenshot of software, webpage, UI, chart, or text document",
  "a human portrait or selfie",
  "a vehicle interior, laptop, phone, or electronic gadget",
  "indoor room furniture, buildings, or architecture",
  "a cooked meal, dish, or beverage",
];

// Measured directly from dataset/raw/ during Phase 0 audit.
// Note: dataset/raw/ contains 10,499 image files (+16 .gitkeep files);
// fruits/Apple has 499 images, not 500.
export const MEASURED_DATASET_STATS = {
  totalRawImages: 10499,
  totalClasses: 19,
  totalDomains: 4,
  nonImageFilesIgnored: 16,
  preprocessingReference: {
    scanned: 10499,
    kept: 10242,
    nearDuplicatesRemoved: 257,
    corrupted: 0,
    crossClassDuplicates: 0,
    trainSplit: 7169,
    valSplit: 1533,
    testSplit: 1540,
  },
  knownShortcuts: {
    roadsCountryMajorityAcc: 0.6387,
    cropsSpeciesMajorityAcc: 0.72,
    fruits100x100Share: 0.7519,
  },
  distribution: [
    { domain: "animals", className: "Butterfly", count: 500 },
    { domain: "animals", className: "Cat", count: 500 },
    { domain: "animals", className: "Chicken", count: 500 },
    { domain: "animals", className: "Cow", count: 500 },
    { domain: "animals", className: "Dog", count: 500 },
    { domain: "animals", className: "Elephant", count: 500 },
    { domain: "animals", className: "Horse", count: 500 },
    { domain: "animals", className: "Sheep", count: 500 },
    { domain: "animals", className: "Spider", count: 500 },
    { domain: "animals", className: "Squirrel", count: 500 },
    { domain: "fruits", className: "Apple", count: 499 },
    { domain: "fruits", className: "Banana", count: 500 },
    { domain: "fruits", className: "Mango", count: 500 },
    { domain: "fruits", className: "Orange", count: 500 },
    { domain: "crops", className: "Healthy", count: 960 },
    { domain: "crops", className: "Diseased", count: 1040 },
    { domain: "roads", className: "Cracks", count: 500 },
    { domain: "roads", className: "Normal_Roads", count: 500 },
    { domain: "roads", className: "Potholes", count: 500 },
  ],
};

export const HF_MODEL_REGISTRY = {
  siglipRouter: "Xenova/siglip-base-patch16-224",
  vitClassifier: "Xenova/vit-base-patch16-224",
  detrDetector: "Xenova/detr-resnet-50",
} as const;

export const DEFAULT_SETTINGS: AppSettings = {
  theme: "dark",
  minSimilarity: 0.2,
  minMargin: 0.05,
  preferWebGPU: true,
  autoRunDetr: true,
};
