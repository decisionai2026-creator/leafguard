"""Central settings for LeafGuard. Change paths/hyperparameters here only."""
from pathlib import Path

# Folder that contains one sub-folder per class, e.g.
# data/PlantVillage/Tomato_Early_blight/*.jpg
DATA_DIR = Path("data/PlantVillage")

MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "leafguard.keras"
CLASSES_PATH = MODEL_DIR / "class_names.json"
REPORTS_DIR = Path("reports")

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15
SEED = 42

# Stage 1: train only the new head (backbone frozen)
HEAD_EPOCHS = 8
HEAD_LR = 1e-3
# Stage 2: unfreeze top of backbone and fine-tune gently
FINE_TUNE_EPOCHS = 10
FINE_TUNE_LR = 1e-5
UNFREEZE_LAST_N = 40  # number of backbone layers to unfreeze
