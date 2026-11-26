# Brain MRI Classification System

A deep learning-based image classification application that uses a Convolutional Neural Network (CNN) to classify brain MRI images into four categories: Glioma, Meningioma, No Tumor, and Pituitary.

TensorFlow and Keras run the CNN, and Streamlit provides the interactive dashboard.

**Note:** This project is developed for educational and research purposes only. It is not intended for clinical diagnosis or medical decision-making.

## Features

- Classifies brain MRI images into four predefined categories.
- Uses a CNN model built with TensorFlow and Keras.
- Performs image preprocessing using OpenCV and NumPy.
- Provides an interactive dashboard using Streamlit.
- Displays the predicted category and confidence score.
- Automatically downloads the trained model from GitHub Releases if it is not available locally.
- Includes a separate About Project page.

## Classification Categories

The model classifies brain MRI images into the following four categories:

| Category | Description |
|---|---|
| Glioma | A type of tumor originating from glial cells. |
| Meningioma | A tumor that develops in the meninges surrounding the brain and spinal cord. |
| No Tumor | MRI images labelled as having no tumor in the dataset. |
| Pituitary | A tumor involving the pituitary gland. |

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | TensorFlow, Keras, CNN |
| Image Processing | OpenCV, NumPy |
| Frontend | Streamlit |
| Machine Learning Evaluation | Scikit-learn |
| Data Visualization | Matplotlib, Seaborn |
| HTTP Requests | Requests |
| Development Environment | Visual Studio Code |

## Project Architecture

Streamlit reads the uploaded image and runs the CNN in the same process.

### Model Loading

The trained CNN model is hosted separately in GitHub Releases because of its large file size.

The project uses a shared model loader (`src/model_loader.py`) to manage model loading:

1. Checks whether the trained model exists in the local `models/` directory.
2. If the model exists, it loads the local file.
3. If the model is missing, it downloads the model automatically from GitHub Releases.
4. Verifies the download against the release SHA-256 checksum and saves it in `models/`.
5. Loads the model for prediction.

Users do not need to download the model manually.

**Trained Model:** [Download brain_tumor_cnn.keras](https://github.com/Anjusha-E/brain-tumor-classification-cnn/releases/download/v1.0.0/brain_tumor_cnn.keras)

## Dataset Description

The project uses a brain MRI image dataset divided into Training and Testing directories.

### Dataset Structure

```text
data/
└── brain_tumor_dataset/
    ├── Training/
    │   ├── glioma/
    │   ├── meningioma/
    │   ├── notumor/
    │   └── pituitary/
    │
    └── Testing/
        ├── glioma/
        ├── meningioma/
        ├── notumor/
        └── pituitary/
```

- **Training:** Used to train the CNN model.
- **Testing:** Used to evaluate the trained model on separate images.
- **Four Classes:** Both directories contain images belonging to the four classification categories.

The dataset is stored locally and excluded from the Git repository. Users who want to retrain or reevaluate the model must provide the dataset in the expected directory structure.

## CNN Model Architecture

A Convolutional Neural Network (CNN) is used to extract image features and classify brain MRI scans.

### Model Configuration

| Parameter | Value |
|---|---|
| Input Image Size | 224 × 224 × 3 |
| Number of Classes | 4 |
| Optimizer | Adam |
| Loss Function | Sparse Categorical Crossentropy |
| Evaluation Metric | Accuracy |

### Model Layers

| Layer | Configuration |
|---|---|
| Input | 224 × 224 × 3 |
| Conv2D | 32 filters |
| MaxPooling2D | Default pool size |
| Conv2D | 64 filters |
| MaxPooling2D | Default pool size |
| Flatten | Feature vector conversion |
| Dense | 128 neurons |
| Output | 4 neurons with Softmax activation |

The Softmax activation function produces probabilities for the four categories. The category with the highest predicted probability is selected as the output.

## Model Evaluation

The trained CNN model was evaluated using the supplied Testing directory.

### Evaluation Results

| Metric | Result |
|---|---:|
| Accuracy on supplied test set | 95.12% (1,247 / 1,311) |
| Accuracy excluding exact training-file matches | 94.87% (1,146 / 1,208) |
| Test Loss | 0.1954 |
| Total Test Images | 1,311 |
| Correct Predictions | 1,247 |
| Incorrect Predictions | 64 |

The supplied Testing directory contains 103 files that match Training files byte-for-byte. This check covers exact duplicates. Near-duplicates and patient-level overlap were not assessed. On the full supplied test set, the model's recall for the glioma class was approximately 88%, meaning some actual glioma images were misclassified during testing.

## Project Structure

```text
brain-tumor-classification-cnn/
│
├── streamlit_app.py
│
├── src/
│   ├── config.py
│   ├── image_preprocessor.py
│   ├── inference.py
│   ├── model_loader.py
│   ├── dataset_builder.py
│   ├── model_builder.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
├── models/
│   └── brain_tumor_cnn.keras  # Downloaded automatically if missing
│
├── data/
│   └── brain_tumor_dataset/   # Local dataset, not included in Git
│
├── notebooks/
├── artifacts/
│   └── evaluation/
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

Follow these steps to run the project locally.

### 1. Clone the Repository

```bash
git clone https://github.com/Anjusha-E/brain-tumor-classification-cnn.git
```

### 2. Navigate to the Project Directory

```bash
cd brain-tumor-classification-cnn
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

**Windows:**

```bash
.venv\Scripts\activate
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Prepare the Model

No manual model download is required.

On the first prediction, `src/model_loader.py` checks whether the trained model exists locally. If it is missing, the model is automatically downloaded from the GitHub Release and saved in the `models/` directory.

An internet connection is required for the initial download.

## Running the Application

Start the dashboard from the project directory.

```bash
python -m streamlit run streamlit_app.py
```

Open http://localhost:8501, upload a JPG, JPEG, or PNG image from the example dataset, and choose **Analyze MRI Image**.

## Evaluation and Training

```bash
python -m src.evaluate
python -m src.predict path/to/example.jpg
```

Evaluation writes the classification report, summary, and confusion matrix to `artifacts/evaluation/`. Running `python -m src.train` trains a new CNN and replaces `models/brain_tumor_cnn.keras`.

## Deploy on Streamlit Community Cloud

Push the project to GitHub and choose the repository and branch in Streamlit Community Cloud. Set the main file path to `streamlit_app.py` and select Python 3.12. The dashboard installs the packages in `requirements.txt` and downloads the approximately 287 MB model on first prediction. Try a sample JPG after the hosted app launches.

## Limitations

- The model is trained on a specific brain MRI dataset.
- Predictions may be unreliable for images that differ significantly from the training data.
- The model may assign unrelated images to one of its four predefined categories.
- Prediction confidence does not guarantee correctness.
- The model has not been clinically validated.
- This application must not be used as a substitute for professional medical evaluation.

## Future Improvements

- Improve model generalization using data augmentation and additional datasets.
- Explore transfer learning with pretrained CNN architectures.
- Implement validation to identify unsupported image inputs.
- Enhance model evaluation and visualization.
- Deploy the application for online access.

## Author

**Anjusha E.**

- GitHub: [Anjusha-E](https://github.com/Anjusha-E)
- LinkedIn: [Anjusha E](https://www.linkedin.com/in/anjusha-e-a73382370/)
- Project Repository: [Brain MRI Classification System](https://github.com/Anjusha-E/brain-tumor-classification-cnn)
