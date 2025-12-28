from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
TRAIN_DIR = RAW_DATA_DIR / "Training"
TEST_DIR = RAW_DATA_DIR / "Testing"
MODELS_DIR = DATA_DIR / "models"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
LOGS_DIR = PROJECT_ROOT / "logs"

# Create directories
for d in [MODELS_DIR, CHECKPOINTS_DIR, LOGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Training params
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 128  # Plus petit dataset que birds
EPOCHS_PHASE1 = 15
EPOCHS_PHASE2 = 15
LEARNING_RATE = 1e-3
VALIDATION_SPLIT = 0.2  # 20% du train pour validation
RANDOM_SEED = 42

# Classes
NUM_CLASSES = 4
CLASS_NAMES = ['glioma', 'meningioma', 'notumor', 'pituitary']

print("✓ Config loaded")
print(f"  Train: {TRAIN_DIR}")
print(f"  Test: {TEST_DIR}")
print(f"  Classes: {NUM_CLASSES}")
print(f"  Batch: {BATCH_SIZE}")
