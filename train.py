import os
import numpy as np
import joblib
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import GridSearchCV
from data_preprocessing import prepare_dataset
import matplotlib.pyplot as plt
import seaborn as sns

def train_svm(X_train, y_train, param_grid=None):
    """
    Train an SVM classifier with optional hyperparameter tuning
    
    Args:
        X_train (numpy.ndarray): Training features
        y_train (numpy.ndarray): Training labels
        param_grid (dict, optional): Hyperparameter grid for GridSearchCV
        
    Returns:
        tuple: (best_model, best_params)
    """
    # Default parameter grid if none provided
    if param_grid is None:
        param_grid = {
            'C': [0.1, 1, 10, 100],
            'gamma': ['scale', 'auto', 0.001, 0.01, 0.1],
            'kernel': ['rbf', 'linear']
        }
    
    print("Training SVM with hyperparameter tuning...")
    
    # Initialize SVM
    svm = SVC(probability=True, random_state=42)
    
    # Perform grid search with cross-validation
    grid_search = GridSearchCV(
        estimator=svm,
        param_grid=param_grid,
        cv=3,
        n_jobs=-1,
        verbose=2,
        scoring='accuracy'
    )
    
    # Fit the model
    grid_search.fit(X_train, y_train)
    
    # Get the best model and parameters
    best_model = grid_search.best_estimator_
    best_params = grid_search.best_params_
    
    print(f"Best parameters: {best_params}")
    print(f"Best cross-validation accuracy: {grid_search.best_score_:.4f}")
    
    return best_model, best_params

def evaluate_model(model, X_test, y_test, class_names=None):
    """
    Evaluate the trained model on test data
    
    Args:
        model: Trained classifier
        X_test (numpy.ndarray): Test features
        y_test (numpy.ndarray): Test labels
        class_names (list, optional): List of class names
    """
    if class_names is None:
        class_names = ['cat', 'dog']
    
    # Make predictions
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nTest Accuracy: {accuracy:.4f}")
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=class_names))
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png')
    plt.close()
    print("Confusion matrix saved as 'confusion_matrix.png'")

def save_model(model, model_dir='models', model_name='svm_model.pkl'):
    """
    Save the trained model to disk
    
    Args:
        model: Trained model to save
        model_dir (str): Directory to save the model
        model_name (str): Name of the model file
    """
    # Create directory if it doesn't exist
    os.makedirs(model_dir, exist_ok=True)
    
    # Save the model
    model_path = os.path.join(model_dir, model_name)
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")

def main():
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # Prepare the dataset
    data_dir = "data/train"  # Update this path to your dataset location
    print("Preparing dataset...")
    X_train, X_test, y_train, y_test = prepare_dataset(data_dir)
    
    # Train the SVM model
    print("\nTraining the SVM model...")
    svm_model, best_params = train_svm(X_train, y_train)
    
    # Evaluate the model
    print("\nEvaluating the model...")
    evaluate_model(svm_model, X_test, y_test)
    
    # Save the trained model
    save_model(svm_model)
    print("\nTraining completed!")

if __name__ == "__main__":
    main()
