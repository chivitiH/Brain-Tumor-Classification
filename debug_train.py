import tensorflow as tf
import os, warnings
from pathlib import Path
import config

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
warnings.filterwarnings('ignore')
tf.get_logger().setLevel('ERROR')

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    tf.config.experimental.set_memory_growth(gpus[0], True)

tf.keras.mixed_precision.set_global_policy('mixed_float16')

AUTOTUNE = tf.data.AUTOTUNE

from tensorflow.keras.applications.efficientnet import preprocess_input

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
    return ds.cache().prefetch(AUTOTUNE)

train_ds = build_dataset(config.TRAIN_DIR, config.BATCH_SIZE, 
                         validation_split=0.2, subset='training', training=True)
val_ds = build_dataset(config.TRAIN_DIR, config.BATCH_SIZE,
                       validation_split=0.2, subset='validation')
test_ds = build_dataset(config.TEST_DIR, config.BATCH_SIZE)

base = tf.keras.applications.EfficientNetB0(
    include_top=False, weights='imagenet', input_shape=(224, 224, 3)
)
base.trainable = False

model = tf.keras.Sequential([
    base,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dropout(0.4),
    tf.keras.layers.Dense(config.NUM_CLASSES, dtype='float32')
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy']
)

print("PHASE 1: Training 5 epochs...")
h1 = model.fit(train_ds, validation_data=val_ds, epochs=5, verbose=1)

print(f"\nPhase 1 history length: {len(h1.history['accuracy'])}")
print(f"Best val_acc Phase 1: {max(h1.history['val_accuracy'])*100:.2f}%")

print("\n" + "="*60)
print("PHASE 2: Fine-tuning...")
print("="*60)

base.trainable = True
print(f"Base trainable BEFORE loop: {base.trainable}")

for layer in base.layers[:-30]:
    layer.trainable = False

trainable_count = sum([1 for layer in base.layers if layer.trainable])
print(f"Trainable layers in base: {trainable_count} / {len(base.layers)}")

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-5),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy']
)

print(f"\nStarting Phase 2 from epoch {len(h1.history['accuracy'])}...")
h2 = model.fit(train_ds, validation_data=val_ds, epochs=5,
               initial_epoch=len(h1.history['accuracy']), verbose=1)

print(f"\nPhase 2 history length: {len(h2.history['accuracy'])}")
print(f"Best val_acc Phase 2: {max(h2.history['val_accuracy'])*100:.2f}%")

test_loss, test_acc = model.evaluate(test_ds, verbose=0)
print(f"\nTest accuracy: {test_acc*100:.2f}%")
