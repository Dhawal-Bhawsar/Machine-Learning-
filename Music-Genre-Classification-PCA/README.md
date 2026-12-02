# 🎵 Music Genre Classification Using PCA and Logistic Regression

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)
![Machine Learning](https://img.shields.io/badge/ML-Scikit--learn-orange)
![Status](https://img.shields.io/badge/Project-Completed-success)

## 📌 Project Overview

This project focuses on classifying music tracks into different genres using Machine Learning techniques.

The project uses numerical music-related features to identify music genres. It applies Principal Component Analysis (PCA) for dimensionality reduction and Logistic Regression for classification.

It also compares the performance of Logistic Regression using PCA-transformed features against the original standardized features.

Additionally, the trained model is used to predict missing genre labels in the dataset.

## 🎯 Project Objectives

- Explore and understand the music dataset.
- Perform data exploration and correlation analysis.
- Handle missing genre labels.
- Encode categorical genre labels using LabelEncoder.
- Standardize numerical features using StandardScaler.
- Apply PCA for dimensionality reduction.
- Train a Logistic Regression classification model.
- Compare model performance with and without PCA.
- Predict missing music genre labels.

## 📂 Dataset Information

The dataset contains numerical music-related features and a categorical target variable called `Genre`.

The dataset includes five music genres:

1. Classical
2. Country
3. Hip-hop
4. Jazz
5. Rock

There are 110 records with missing genre labels.

### Features Used

- Tempo
- Dynamics Range
- Vocal Presence
- Percussion Strength
- String Instrument Detection
- Electronic Element Presence
- Rhythm Complexity
- Drums Influence
- Distorted Guitar
- Metal Frequencies
- Ambient Sound Influence
- Instrumental Overlaps

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| SciPy | Scientific computing |
| Scikit-learn | Machine learning |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Jupyter Notebook | Development environment |

## ⚙️ Project Workflow

### 1. Data Exploration

- Loaded the dataset using Pandas.
- Examined dataset structure and data types.
- Identified missing genre values.
- Explored the distribution of music genres.

### 2. Data Cleaning and Preprocessing

- Created a copy of the original dataset.
- Removed records with missing genre labels for model training.
- Separated features and target variables.
- Converted categorical genre labels into numerical values using LabelEncoder.

### 3. Exploratory Data Analysis

Visualized the distribution of music genres using Seaborn.

**Genre Distribution**

<img width="502" height="416" alt="image" src="https://github.com/user-attachments/assets/2d53934c-ce49-4244-bd80-58f78101e915" />

### 4. Correlation Analysis

Generated a correlation matrix to examine relationships between numerical features and encoded genre labels.

**Correlation Heatmap**

<img width="1089" height="837" alt="image" src="https://github.com/user-attachments/assets/4838a942-61b8-44d1-ada0-4a7408f02590" />

### 5. Feature Standardization

Applied StandardScaler to standardize numerical features before performing PCA.

### 6. Principal Component Analysis (PCA)

- Applied PCA to the standardized dataset.
- Calculated explained variance ratios.
- Visualized cumulative explained variance.
- Selected 8 principal components based on the explained variance analysis.

**Explained Variance by Principal Components**

<img width="611" height="388" alt="image" src="https://github.com/user-attachments/assets/8dbf9cd7-4474-4e25-8172-1ddd32011b36" />

### 7. Model Training

Implemented Logistic Regression using two approaches.

**Model 1: PCA-Based Logistic Regression**

- Used eight principal components as input features.
- Trained a Logistic Regression classifier.
- Generated predictions on the testing dataset.

**Model 2: Original Features Logistic Regression**

- Used the original standardized numerical features.
- Trained another Logistic Regression classifier.
- Evaluated its classification performance.

### 8. Model Evaluation

Evaluated both models using:

- Accuracy Score
- Precision
- Recall
- F1-score
- Classification Report

### 9. Missing Genre Prediction

- Identified records with missing genre values.
- Standardized their numerical features using the fitted scaler.
- Transformed the features using PCA.
- Predicted missing genres using the trained PCA-based Logistic Regression model.
- Stored predictions in a new column called `Predicted_Genre`.

## 📊 Model Performance and Results

Both models were evaluated using a 70:30 training-testing split.

### Accuracy Comparison

| Model | Accuracy |
|---|---:|
| PCA-Based Logistic Regression | 53.56% |
| Original Features Logistic Regression | 52.81% |

The PCA-based model achieved slightly higher accuracy than the model trained using the original standardized features.

### Classification Report – PCA Model

| Genre | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Classical | 0.89 | 0.98 | 0.93 |
| Country | 0.32 | 0.23 | 0.27 |
| Hip-hop | 0.49 | 0.44 | 0.46 |
| Jazz | 0.41 | 0.42 | 0.42 |
| Rock | 0.51 | 0.63 | 0.56 |

### Key Observations

- Classical music achieved the highest F1-score.
- Country music had the lowest classification performance.
- PCA reduced the number of input features from 12 to 8.
- The PCA-based model achieved approximately 53.56% accuracy.
- The model was also used to predict 110 missing genre labels.

## 📁 Project Structure

```text
Music-Genre-Classification-PCA/
│
├── Music_Genre_Classification_PCA.ipynb
│
├── music_dataset_mod.csv
│
├── Music_Data_Legend.xlsx
│
├── requirements.txt
│
├── README.md
│
└── images/
    ├── genre_distribution.png
    ├── correlation_heatmap.png
    └── explained_variance.png
```

## 🚀 How to Run the Project

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Navigate to the Project Folder

```bash
cd Music-Genre-Classification-PCA
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Launch Jupyter Notebook

```bash
jupyter notebook
```

### Step 5: Run the Notebook

Open `Music_Genre_Classification_PCA.ipynb` and execute the cells sequentially.

**Note:** Keep the dataset file in the same directory as the notebook.

## 📌 Conclusion

This project demonstrates the application of data preprocessing, exploratory data analysis, dimensionality reduction and supervised machine learning for music genre classification.

By comparing PCA-transformed features with original standardized features, the project explores the effect of dimensionality reduction on classification performance.

It also demonstrates the use of machine learning techniques to predict missing genre information.

## 👨‍💻 Author

**Dhawal Bhawsar**

GitHub: [Your GitHub Profile](https://github.com/Dhawal-Bhawsar)


