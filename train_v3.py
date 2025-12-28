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

print("🧠 BRAIN TUMOR V3 - AGGRESSIVE AUGMENTATION")

from tensorflow.keras.applications.efficientnet import preprocess_input

def build_dataset(directory, batch_size, validation_split=None, subset=None, training=False):
    ds = tf.keras.preprocessing.image_dataset_from_directory(
        directory, image_size=config.IMAGE_SIZE, batch_size=batch_size,
        label_mode='int', shuffle=True, seed=config.RANDOM_SEED,
        validation_split=validation_split, subset=subset
    )
    
    if training:
        # AUGMENTATION ULTRA AGRESSIVE pour IRM
        aug = tf.keras.Sequential([
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomFlip("vertical"),  # Nouveau !
            tf.keras.layers.RandomRotation(0.3),  # 30% au lieu de 15%
            tf.keras.layers.RandomZoom(0.25),  # 25% au lieu de 15%
            tf.keras.layers.RandomContrast(0.3),  # 30% au lieu de 20%
            tf.keras.layers.RandomBrightness(0.2),  # Nouveau !
            tf.keras.layers.RandomTranslation(0.15, 0.15),  # Nouveau !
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

# ARCHITECTURE PLUS PROFONDE
base = tf.keras.applications.EfficientNetB0(
    include_top=False, weights='imagenet', input_shape=(224, 224, 3)
)
base.trainable = False

model = tf.keras.Sequential([
    base,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dense(256, activation='relu', dtype='float32'),  # Nouveau !
    tf.keras.layers.Dropout(0.5),  # Plus de dropout
    tf.keras.layers.Dense(config.NUM_CLASSES, dtype='float32')
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy']
)

# PHASE 1 - Plus d'epochs
print("\n⚡ PHASE 1: Frozen (30 epochs)")
t1 = time.time()
h1 = model.fit(train_ds, validation_data=val_ds, epochs=30, verbose=1)
t1 = time.time() - t1

# PHASE 2 - Fine-tuning complet
print("\n⚡ PHASE 2: Fine-tuning (20 epochs)")
base.trainable = True
for layer in base.layers[:-50]:  # Plus de layers trainables (50 au lieu de 30)
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(5e-6),  # LR encore plus petit
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy']
)

t2 = time.time()
h2 = model.fit(train_ds, validation_data=val_ds, epochs=20, verbose=1)
t2 = time.time() - t2

print(f"\nTotal: {(t1+t2)/60:.1f} min")

test_loss, test_acc = model.evaluate(test_ds, verbose=0)
print(f"Test accuracy: {test_acc*100:.2f}%")

model.save(config.MODELS_DIR / "brain_tumor_v3.keras")
print("Done!")
