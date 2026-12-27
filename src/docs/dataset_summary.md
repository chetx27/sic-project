
# Dataset Summary

## 1. Overview

This project contains image datasets for four categories:
- Animals
- Fruits
- Crops
- Roads

Total number of images: 10,500

Total number of classes: 19

## 2. Dataset Distribution

| Category | Class | Number of Images |
|---|---|---:|
| Animals | Butterfly | 500 |
| Animals | Cat | 500 |
| Animals | Chicken | 500 |
| Animals | Cow | 500 |
| Animals | Dog | 500 |
| Animals | Elephant | 500 |
| Animals | Horse | 500 |
| Animals | Sheep | 500 |
| Animals | Spider | 500 |
| Animals | Squirrel | 500 |
| Fruits | Apple | 500 |
| Fruits | Banana | 500 |
| Fruits | Mango | 500 |
| Fruits | Orange | 500 |
| Crops | Healthy | 960 |
| Crops | Diseased | 1040 |
| Roads | Cracks | 500 |
| Roads | Normal_Roads | 500 |
| Roads | Potholes | 500 |
| **Total** | **19 classes** | **10,500** |

## 3. Image Quality Check

Automated image validation was performed using Python and Pillow.

| Quality Check | Result |
|---|---:|
| Total images checked | 10,500 |
| Corrupted images detected | 0 |
| Exact duplicate images detected | 0 |

## 4. Validation Method

- Checked whether image files could be opened and verified.
- Used SHA-256 hashing to identify exact duplicate files.
- Scanned all image classes under `dataset/raw/`.
- No images were deleted or modified during validation.

## 5. Conclusion

All 10,500 images across 19 classes passed the automated file integrity check. No corrupted images or exact duplicate files were detected.

Note: Visual relevance and visually similar images require additional review.

