
from pathlib import Path

project = Path(__file__).parent

folders = [
    "dataset/raw",
    "dataset/processed",
    "dataset/train",
    "dataset/validation",
    "dataset/test",
    "notebooks",
    "models",
    "src",
]

files = [
    "notebooks/dataset_analysis.ipynb",
    "notebooks/preprocessing.ipynb",
    "notebooks/model_training.ipynb",
    "notebooks/model_evaluation.ipynb",
    "src/data_collection.py",
    "src/preprocessing.py",
    "src/model_development.py",
    "src/model_training.py",
    "src/evaluation.py",
    "app.py",
    "requirements.txt",
    "README.md",
    ".gitignore",
]

for folder in folders:
    path = project / folder
    path.mkdir(parents=True, exist_ok=True)
    (path / ".gitkeep").touch(exist_ok=True)

for file in files:
    path = project / file

    if not path.exists():
        if path.suffix == ".ipynb":
            path.write_text(
                '{"cells":[],"metadata":{},"nbformat":4,"nbformat_minor":5}',
                encoding="utf-8"
            )
        else:
            path.touch()

print("Project folders and files created successfully!")
