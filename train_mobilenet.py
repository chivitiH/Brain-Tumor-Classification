import tensorflow as tf
import os, warnings, time
import config

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
warnings.filterwarnings('ignore')
tf.get_logger().setLevel('ERROR')

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    tf.config.experimental.set_memory_growth(gpus[0], True)

tf.keras.mixed_precision.set_global_policy('mixed_float16')

AUTOTUNE = tf.data.AUTOTUNE

print("🧠 BRAIN TUMOR - MobileNetV2 (PETIT MODÈLE)")

from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

def build_dataset(directory, batch_size, validation_split=None, subset=None, training=False):
    ds = tf.keras.preprocessing.image_dataset_from_directory(
        directory, image_size=config.IMAGE_SIZE, batch_size=batch_size,
        label_mode='int', shuffle=True, seed=config.RANDOM_SEED,
        validation_split=validation_split, subset=subset
    )
    
    if training:
        aug = tf.keras.Sequential([
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.15),
            tf.keras.layers.RandomZoom(0.15),
            tf.keras.layers.RandomContrast(0.2),
        ])
        ds = ds.map(lambda x, y: (aug(x, training=True), y), num_parallel_calls=AUTOTUNE)
    
    ds = ds.map(lambda x, y: (preprocess_input(x), y), num_parallel_calls=AUTOTUNE)
    return ds.prefetch(AUTOTUNE)

train_ds = build_dataset(config.TRAIN_DIR, config.BATCH_SIZE, 
                         validation_split=0.2, subset='training', training=True)
val_ds = build_dataset(config.TRAIN_DIR, config.BATCH_SIZE,
                       validation_split=0.2, subset='validation')
test_ds = build_dataset(config.TEST_DIR, config.BATCH_SIZE)

print(f"Classes: {config.NUM_CLASSES}, Batch: {config.BATCH_SIZE}")

# MOBILENETV2 - Plus petit = mieux pour petit dataset
base = tf.keras.applications.MobileNetV2(
    include_top=False, weights='imagenet', input_shape=(224, 224, 3)
)
base.trainable = False

model = tf.keras.Sequential([
    base,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dropout(0.3),  # Moins de dropout
    tf.keras.layers.Dense(config.NUM_CLASSES, dtype='float32')
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(2e-3),  # LR plus élevé
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy']
)

print("\n⚡ PHASE 1: Frozen (25 epochs)")
t1 = time.time()
h1 = model.fit(train_ds, validation_data=val_ds, epochs=25, verbose=1)
t1 = time.time() - t1

print("\n⚡ PHASE 2: Fine-tuning (20 epochs)")
base.trainable = True
for layer in base.layers[:-40]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-5),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy']
)

t2 = time.time()
h2 = model.fit(train_ds, validation_data=val_ds, epochs=20, verbose=1)
t2 = time.time() - t2

print(f"\nTotal: {(t1+t2)/60:.1f} min")

test_loss, test_acc = model.evaluate(test_ds, verbose=0)
print(f"Test accuracy: {test_acc*100:.2f}%")

model.save(config.MODELS_DIR / "brain_tumor_mobilenet.keras")
print("Done!")
