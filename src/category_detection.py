"""
Category Detection Dataset Loader.

Identifies whether an image belongs to Roads, Crops,
Fruits, or Animals.
"""

import tensorflow as tf
from pathlib import Path
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


CATEGORY_NAMES = ["roads", "crops", "fruits", "animals"]


def load_category_split(
    processed_dir="dataset/processed",
    split="train",
    image_size=(224, 224),
    batch_size=32
):
    """
    Load images from all four categories.

    All images inside one category receive the same
    category label, regardless of their class folder.
    """

    combined_dataset = None

    for category_index, category in enumerate(CATEGORY_NAMES):

        category_path = Path(processed_dir) / category / split

        if not category_path.exists():
            raise FileNotFoundError(
                f"Dataset folder not found: {category_path}"
            )

        dataset = tf.keras.utils.image_dataset_from_directory(
            category_path,
            image_size=image_size,
            batch_size=batch_size,
            label_mode="int",
            shuffle=(split == "train")
        )

        def assign_category(images, labels, index=category_index):
            images = preprocess_input(images)

            category_labels = tf.fill(
                [tf.shape(images)[0]], index
            )

            category_labels = tf.one_hot(
                category_labels,
                depth=len(CATEGORY_NAMES)
            )

            return images, category_labels

        dataset = dataset.map(
            assign_category,
            num_parallel_calls=tf.data.AUTOTUNE
        )

        if combined_dataset is None:
            combined_dataset = dataset
        else:
            combined_dataset = combined_dataset.concatenate(dataset)

    if split == "train":
        combined_dataset = combined_dataset.shuffle(1000)

    return combined_dataset.prefetch(tf.data.AUTOTUNE)


def load_category_datasets(processed_dir="dataset/processed"):
    """
    Load training, validation and testing datasets.
    """

    train_dataset = load_category_split(
        processed_dir, "train"
    )

    validation_dataset = load_category_split(
        processed_dir, "validation"
    )

    test_dataset = load_category_split(
        processed_dir, "test"
    )

    return train_dataset, validation_dataset, test_dataset