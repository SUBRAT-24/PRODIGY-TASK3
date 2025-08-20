import os
import zipfile
import shutil

def setup_manual_dataset(zip_path):
    """
    Set up the dataset from a manually downloaded zip file
    
    Args:
        zip_path (str): Path to the downloaded dogs-vs-cats.zip file
    """
    # Create necessary directories
    os.makedirs('data/train/cat', exist_ok=True)
    os.makedirs('data/train/dog', exist_ok=True)
    
    try:
        print("Extracting files...")
        # Extract the main zip file
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall('data/')
        
        # Extract the train.zip that was inside
        train_zip = 'data/train.zip'
        if os.path.exists(train_zip):
            with zipfile.ZipFile(train_zip, 'r') as zip_ref:
                zip_ref.extractall('data/train/')
            
            # Organize files into cat and dog directories
            print("Organizing files...")
            train_dir = 'data/train/'
            for filename in os.listdir(train_dir):
                if filename.endswith('.jpg'):
                    class_name = filename.split('.')[0]  # 'cat' or 'dog'
                    try:
                        shutil.move(
                            os.path.join(train_dir, filename),
                            os.path.join(train_dir, class_name, filename)
                        )
                    except (FileExistsError, OSError) as e:
                        print(f"Skipping {filename}: {str(e)}")
                        continue
            
            # Clean up
            os.remove(train_zip)
            print("Setup complete!")
            print("Dataset is ready at 'data/train/'")
        else:
            print("Error: train.zip not found in the downloaded files.")
    
    except Exception as e:
        print(f"An error occurred: {str(e)}")
        print("\nPlease make sure you've downloaded the dataset from:")
        print("https://www.kaggle.com/c/dogs-vs-cats/data")
        print("and provide the correct path to the downloaded zip file.")

if __name__ == "__main__":
    zip_path = input("Enter the path to the downloaded dogs-vs-cats.zip file: ")
    setup_manual_dataset(zip_path)
