import os
import cv2
import numpy as np
from tqdm import tqdm
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

def load_data(data_dir, img_size=(64, 64), max_samples=1000):
    """
    Load and preprocess the cat and dog images
    
    Args:
        data_dir (str): Path to the directory containing 'cat' and 'dog' subdirectories
        img_size (tuple): Target size for resizing images
        max_samples (int): Maximum number of samples per class to load
        
    Returns:
        tuple: (X, y) where X is the array of images and y is the array of labels
    """
    X = []
    y = []
    
    # Define class names and their corresponding labels
    classes = {'cat': 0, 'dog': 1}
    
    for class_name, class_label in classes.items():
        class_dir = os.path.join(data_dir, class_name)
        if not os.path.exists(class_dir):
            continue
            
        print(f"Loading {class_name} images...")
        count = 0
        
        for img_name in tqdm(os.listdir(class_dir)[:max_samples]):
            img_path = os.path.join(class_dir, img_name)
            try:
                # Read and preprocess the image
                img = cv2.imread(img_path)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Convert to RGB
                img = cv2.resize(img, img_size)  # Resize to consistent dimensions
                img = img / 255.0  # Normalize pixel values to [0, 1]
                
                X.append(img)
                y.append(class_label)
                count += 1
                
                if count >= max_samples:
                    break
                    
            except Exception as e:
                print(f"Error loading {img_path}: {e}")
    
    return np.array(X), np.array(y)

def extract_features(images):
    """
    Extract HOG (Histogram of Oriented Gradients) features from images
    
    Args:
        images (numpy.ndarray): Array of images
        
    Returns:
        numpy.ndarray: Extracted features
    """
    from skimage.feature import hog
    from skimage import exposure
    
    features = []
    
    for img in tqdm(images, desc="Extracting features"):
        # Convert to grayscale for HOG
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        
        # Compute HOG features
        fd = hog(gray, orientations=9, pixels_per_cell=(8, 8),
                 cells_per_block=(2, 2), visualize=False)
        
        features.append(fd)
    
    return np.array(features)

def prepare_dataset(data_dir, test_size=0.2, random_state=42):
    """
    Prepare the dataset by loading, preprocessing, and splitting into train/test sets
    
    Args:
        data_dir (str): Path to the dataset directory
        test_size (float): Proportion of the dataset to include in the test split
        random_state (int): Random seed for reproducibility
        
    Returns:
        tuple: (X_train, X_test, y_train, y_test)
    """
    # Load and preprocess the data
    X, y = load_data(data_dir)
    
    # Extract features
    X_features = extract_features(X)
    
    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X_features, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    print(f"Dataset prepared. Train shape: {X_train.shape}, Test shape: {X_test.shape}")
    print(f"Class distribution - Train: {np.bincount(y_train)}, Test: {np.bincount(y_test)}")
    
    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    # Example usage
    data_dir = "data/train"  # Update this path to your dataset location
    X_train, X_test, y_train, y_test = prepare_dataset(data_dir)
    print("Data preprocessing completed!")
