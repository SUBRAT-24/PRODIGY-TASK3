# Cat vs Dog Classifier using SVM

This project implements a Support Vector Machine (SVM) classifier to distinguish between images of cats and dogs. The model uses Histogram of Oriented Gradients (HOG) features for image representation.

## Project Structure

```
.
├── data/                    # Directory for dataset
│   └── train/               # Training images
│       ├── cat/             # Cat images
│       └── dog/             # Dog images
├── models/                  # Directory for saved models
├── data_preprocessing.py    # Script for data loading and preprocessing
├── train.py                 # Script for training the model
├── predict.py               # Script for making predictions
├── requirements.txt         # Project dependencies
└── README.md                # This file
```

## Prerequisites

- Python 3.7+
- pip (Python package manager)
- Kaggle API (for downloading the dataset)

## Setup Instructions

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Download the Dataset**:
   - Download the dataset from [Kaggle Dogs vs Cats](https://www.kaggle.com/c/dogs-vs-cats/data)
   - Extract the downloaded archive and place the images in the following structure:
     ```
     data/
     └── train/
         ├── cat/
         │   ├── cat.0.jpg
         │   ├── cat.1.jpg
         │   └── ...
         └── dog/
             ├── dog.0.jpg
             ├── dog.1.jpg
             └── ...
     ```

## Usage

### Training the Model

To train the SVM model with default parameters:

```bash
python train.py
```

This will:
1. Load and preprocess the images
2. Extract HOG features
3. Train an SVM classifier with hyperparameter tuning
4. Save the trained model to `models/svm_model.pkl`
5. Generate a confusion matrix as `confusion_matrix.png`

### Making Predictions

To classify a single image:

```bash
python predict.py path/to/your/image.jpg
```

To classify all images in a directory:

```bash
python predict.py path/to/images/directory/
```

## Model Performance

The model's performance will be displayed after training, including:
- Test accuracy
- Classification report (precision, recall, f1-score)
- Confusion matrix (saved as an image)

## Customization

You can modify the following parameters in the code:
- Image size in `data_preprocessing.py`
- HOG parameters in `extract_features()` function
- SVM hyperparameters in `train_svm()` function

## Notes

- The default configuration processes images at 64x64 pixels for efficiency
- For better accuracy, you can increase the image size or use more training samples
- Training time will increase with larger images and more samples

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
