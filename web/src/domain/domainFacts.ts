export interface DomainFact {
  title: string;
  body: string;
  sourceLabel: string;
  disclaimer?: string;
}

const INSPECTION_DISCLAIMER_ROADS =
  "Automated model output only. Not a professional road engineering or safety inspection.";
const INSPECTION_DISCLAIMER_CROPS =
  "Automated model output only. Not an agronomic or plant pathology diagnosis.";

const FACTS_BY_DOMAIN: Record<string, DomainFact> = {
  roads: {
    title: "Road surface classes",
    body: "Dataset labels come from Road Damage Dataset 2022 (RDD2022): Cracks, Normal_Roads, and Potholes. Source country metadata alone reaches 64.6% accuracy on the held-out group test split (chance 33.3%).",
    sourceLabel: "RDD2022 / docs/DATA_CARD.md",
    disclaimer: INSPECTION_DISCLAIMER_ROADS,
  },
  crops: {
    title: "Crop leaf classes",
    body: "Dataset labels come from PlantVillage lab-background photographs grouped into Healthy and Diseased across 14 plant species. Mean RGB colour alone reaches 71.0% accuracy on the group test split; field performance is unmeasured.",
    sourceLabel: "PlantVillage / docs/DATA_CARD.md",
    disclaimer: INSPECTION_DISCLAIMER_CROPS,
  },
  fruits: {
    title: "Fruit classes",
    body: "The dataset contains four classes (Apple, Banana, Mango, Orange) with 1,503 of 1,999 images sized 100×100 (Fruits-360, CC-BY-SA-4.0). Mean RGB colour alone reaches 75.4% accuracy on the group test split.",
    sourceLabel: "Fruits-360 / docs/DATA_CARD.md",
  },
  animals: {
    title: "Animal classes",
    body: "The dataset contains 10 species: Butterfly, Cat, Chicken, Cow, Dog, Elephant, Horse, Sheep, Spider, and Squirrel (500 images each). Per-image rights remain unverified.",
    sourceLabel: "Animals-10 / docs/DATA_CARD.md",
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
