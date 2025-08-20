import os
import cv2
import numpy as np
import joblib
import argparse
from data_preprocessing import extract_features

def load_model(model_path='models/svm_model.pkl'):
    """
    Load the trained SVM model
    
    Args:
        model_path (str): Path to the saved model file
        
    Returns:
        The loaded model
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at {model_path}. Please train the model first.")
    
    return joblib.load(model_path)

def preprocess_image(image_path, img_size=(64, 64)):
    """
    Preprocess a single image for prediction
    
    Args:
        image_path (str): Path to the image file
        img_size (tuple): Target size for resizing images
        
    Returns:
        numpy.ndarray: Preprocessed image
    """
    # Read and preprocess the image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image at {image_path}")
        
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Convert to RGB
    img = cv2.resize(img, img_size)  # Resize to match training size
    img = img / 255.0  # Normalize pixel values
    
    return img

def predict_image(image_path, model, img_size=(64, 64)):
    """
    Make a prediction on a single image
    
    Args:
        image_path (str): Path to the image file
        model: Trained SVM model
        img_size (tuple): Target size for resizing images
        
    Returns:
        tuple: (predicted_class, confidence, class_probabilities)
    """
    # Preprocess the image
    img = preprocess_image(image_path, img_size)
    
    # Extract features
    features = extract_features(np.array([img]))
    
    # Make prediction
    predicted_class = model.predict(features)[0]
    probabilities = model.predict_proba(features)[0]
    confidence = max(probabilities)
    
    # Map class index to label
    class_names = {0: 'cat', 1: 'dog'}
    predicted_label = class_names[predicted_class]
    
    return predicted_label, confidence, probabilities

def main():
    # Set up argument parser
    parser = argparse.ArgumentParser(description='Classify cat and dog images using a trained SVM model')
    parser.add_argument('image_path', type=str, help='Path to the image file or directory containing images')
    parser.add_argument('--model', type=str, default='models/svm_model.pkl', 
                       help='Path to the trained model file')
    args = parser.parse_args()
    
    # Load the model
    try:
        model = load_model(args.model)
        print(f"Loaded model from {args.model}")
    except Exception as e:
        print(f"Error loading model: {e}")
        return
    
    # Check if the input is a directory or a single file
    if os.path.isdir(args.image_path):
        # Process all images in the directory
        image_files = [f for f in os.listdir(args.image_path) 
                      if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        if not image_files:
            print(f"No image files found in {args.image_path}")
            return
            
        print(f"Found {len(image_files)} images. Processing...\n")
        
        for img_file in image_files:
            img_path = os.path.join(args.image_path, img_file)
            try:
                label, confidence, _ = predict_image(img_path, model)
                print(f"{img_file}: Predicted as '{label}' with {confidence*100:.2f}% confidence")
            except Exception as e:
                print(f"Error processing {img_file}: {e}")
    else:
        # Process a single image
        try:
            label, confidence, probs = predict_image(args.image_path, model)
            print(f"\nPrediction for {os.path.basename(args.image_path)}:")
            print(f"- Predicted class: {label}")
            print(f"- Confidence: {confidence*100:.2f}%")
            print("\nClass probabilities:")
            print(f"  Cat: {probs[0]*100:.2f}%")
            print(f"  Dog: {probs[1]*100:.2f}%")
        except Exception as e:
            print(f"Error: {e}")

if __name__ == "__main__":
    main()
