import type { DomainFact } from "./types";

const INSPECTION_DISCLAIMER_ROADS =
  "Automated model output only. Not a professional road engineering or safety inspection.";
const INSPECTION_DISCLAIMER_CROPS =
  "Automated model output only. Not an agronomic or plant pathology diagnosis.";

const FACTS_BY_DOMAIN: Record<string, DomainFact> = {
  roads: {
    title: "Road surface classes",
    body: "Dataset labels come from Road Damage Dataset 2022 (RDD2022): Cracks, Normal_Roads, and Potholes. Source country strongly correlates with label in the current raw dataset (63.87% majority accuracy from filename prefix alone).",
    sourceLabel: "RDD2022 / src/docs/dataset_sources.md",
    disclaimer: INSPECTION_DISCLAIMER_ROADS,
  },
  crops: {
    title: "Crop leaf classes",
    body: "Dataset labels come from PlantVillage lab-background photographs grouped into Healthy and Diseased across 14 plant species. Field performance on real farm lighting and backgrounds is currently unmeasured.",
    sourceLabel: "PlantVillage / src/docs/dataset_sources.md",
    disclaimer: INSPECTION_DISCLAIMER_CROPS,
  },
  fruits: {
    title: "Fruit classes",
    body: "The dataset contains four classes (Apple, Banana, Mango, Orange) with 1,503 of 1,999 images sized 100×100. Other fruit varieties are not represented in the training set.",
    sourceLabel: "src/docs/dataset_sources.md",
  },
  animals: {
    title: "Animal classes",
    body: "The dataset contains 10 species: Butterfly, Cat, Chicken, Cow, Dog, Elephant, Horse, Sheep, Spider, and Squirrel (500 images each).",
    sourceLabel: "src/docs/dataset_sources.md",
  },
};

export function getDomainFact(domain: string): DomainFact | null {
  return FACTS_BY_DOMAIN[domain] ?? null;
}

export function getDomainDisclaimer(domain: string): string | null {
  if (domain === "roads") return INSPECTION_DISCLAIMER_ROADS;
  if (domain === "crops") return INSPECTION_DISCLAIMER_CROPS;
  return null;
}
