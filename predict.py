import tensorflow as tf
import numpy as np
from pathlib import Path
import sys

# Supprimer warnings
import os, warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
warnings.filterwarnings('ignore')

CLASS_NAMES = ['glioma', 'meningioma', 'notumor', 'pituitary']

def load_and_preprocess(image_path):
    """Charger et préprocesser une image"""
    img = tf.keras.preprocessing.image.load_img(
        image_path, target_size=(224, 224)
    )
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = tf.expand_dims(img_array, 0)
    
    # Preprocessing MobileNetV2
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
    img_array = preprocess_input(img_array)
    
    return img_array

def predict_image(model_path, image_path):
    """Prédire la classe d'une image"""
    
    # Charger modèle
    print(f"Loading model from {model_path}...")
    model = tf.keras.models.load_model(model_path)
    
    # Préprocesser image
    print(f"Analyzing {image_path}...")
    img = load_and_preprocess(image_path)
    
    # Prédiction
    predictions = model.predict(img, verbose=0)
    scores = tf.nn.softmax(predictions[0])
    
    # Résultats
    predicted_class = CLASS_NAMES[np.argmax(scores)]
    confidence = 100 * np.max(scores)
    
    print("\n" + "="*50)
    print(f"🧠 PREDICTION: {predicted_class.upper()}")
    print(f"📊 Confidence: {confidence:.2f}%")
    print("="*50)
    
    # Top 3
    print("\nTop 3 predictions:")
    top3_idx = np.argsort(scores)[-3:][::-1]
    for idx in top3_idx:
        print(f"  {CLASS_NAMES[idx]:12s}: {100*scores[idx]:5.2f}%")
    
    return predicted_class, confidence

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python predict.py <image_path>")
        print("Example: python predict.py data/raw/Testing/glioma/1.jpg")
        sys.exit(1)
    
    image_path = sys.argv[1]
    
    if not Path(image_path).exists():
        print(f"Error: Image not found at {image_path}")
        sys.exit(1)
    
    model_path = "data/models/brain_tumor_mobilenet.keras"
    
    if not Path(model_path).exists():
        print(f"Error: Model not found at {model_path}")
        print("Please train the model first: python train_mobilenet.py")
        sys.exit(1)
    
    predict_image(model_path, image_path)
