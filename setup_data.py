import os
import zipfile
from kaggle.api.kaggle_api_extended import KaggleApi

def setup_data():
    # Create directories
    os.makedirs('data/train/cat', exist_ok=True)
    os.makedirs('data/train/dog', exist_ok=True)
    
    # Initialize Kaggle API
    api = KaggleApi()
    api.authenticate()
    
    # Download dataset
    print("Downloading dataset...")
    api.competition_download_files('dogs-vs-cats', path='data/')
    
    # Extract files
    print("Extracting files...")
    with zipfile.ZipFile('data/dogs-vs-cats.zip', 'r') as zip_ref:
        zip_ref.extractall('data/')
    
    # Extract train archive
    with zipfile.ZipFile('data/train.zip', 'r') as zip_ref:
        zip_ref.extractall('data/train/')
    
    # Move images to respective class folders
    print("Organizing files...")
    train_dir = 'data/train/'
    for filename in os.listdir(train_dir):
        if filename.endswith('.jpg'):
            class_name = filename.split('.')[0]  # 'cat' or 'dog'
            try:
                os.rename(
                    os.path.join(train_dir, filename),
                    os.path.join(train_dir, class_name, filename)
                )
            except FileExistsError:
                # Skip if file already exists in target
                continue
    
    # Clean up zip files to save space
    os.remove('data/dogs-vs-cats.zip')
    os.remove('data/train.zip')
    os.remove('data/sampleSubmission.csv')
    
    print("Setup complete!")

if __name__ == "__main__":
    setup_data()
