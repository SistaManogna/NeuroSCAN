🧠 NeuroSCAN – Multimodal Brain MRI Tumor Analysis Prototype

### An AI-powered system for Brain Tumor Classification, Segmentation, Clinical Report Analysis and Multimodal Consistency Verification

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/Deep%20Learning-PyTorch-red)
![Scikit Learn](https://img.shields.io/badge/ML-Scikit--Learn-orange)
![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-FF4B4B)
![Status](https://img.shields.io/badge/Project-Research%20Prototype-purple)

---

## 📌 1. Overview

NeuroSCAN is a multimodal AI-based brain MRI analysis prototype designed to assist in the analysis of brain tumor images and associated clinical information.

Traditional brain tumor analysis often involves examining MRI scans, identifying tumor regions, classifying tumor types and interpreting radiology reports as separate processes.

NeuroSCAN integrates these tasks into a unified pipeline using Machine Learning, Deep Learning, Computer Vision and Natural Language Processing.

The system combines:

- **MRI Classification:** Identifies the category of a brain MRI scan.
- **Tumor Segmentation:** Identifies and highlights suspected tumor regions.
- **Clinical NLP:** Extracts relevant medical information from radiology reports.
- **Multimodal Fusion:** Checks consistency between image-based predictions and clinical text findings.
- **Explainable AI:** Uses Grad-CAM to visualize image regions influencing model predictions.
- **Pipeline Monitoring:** Tracks model execution, predictions and validation results.

The objective is to provide a structured, explainable and integrated analysis workflow rather than relying on a single prediction model.

> **Disclaimer:** NeuroSCAN is an educational and research prototype. It is not a clinically validated diagnostic system and must not be used as a substitute for professional medical evaluation.

---

## 🎯 2. Problem Statement

Brain tumor analysis involves multiple tasks:

1. Identifying whether a tumor is present.
2. Determining the possible tumor category.
3. Identifying the tumor's location and boundaries.
4. Extracting relevant findings from radiology reports.
5. Comparing imaging findings with clinical information.

Developing separate models for each task can result in fragmented outputs and make it difficult to interpret the overall findings.

NeuroSCAN addresses this challenge by integrating multiple AI components into one analysis pipeline and introducing consistency checks between their outputs.

---

## 💡 3. Key Features

| Feature | Description |
|---|---|
| Four-class classification | Predicts one of four MRI categories |
| Tumor segmentation | Uses U-Net to identify tumor regions |
| Multiple ML models | Supports traditional ML and deep learning approaches |
| Model switching | Allows comparison between available classification models |
| Probability visualization | Displays class-wise prediction probabilities |
| Clinical NLP | Processes radiology-report text |
| Multimodal fusion | Checks agreement between image and text findings |
| Grad-CAM | Generates visual explanations for CNN predictions |
| Pipeline audit | Tracks execution and model outputs |
| Error handling | Includes predefined fallback and retry mechanisms |

---

## 🗂️ 4. Datasets

NeuroSCAN uses three datasets, each serving a different analytical purpose.

### Dataset 1: Brain Tumor MRI Classification Dataset

**Purpose:** Multi-class brain tumor classification.

- Approximately 3,264 MRI images.
- Four classification categories:
  - Glioma
  - Meningioma
  - Pituitary
  - No Tumor

**Models implemented:**

- SVM with HOG feature extraction
- Random Forest
- XGBoost
- Artificial Neural Network (ANN/MLP)
- Convolutional Neural Network (CNN)
- ResNet18

**Objective:** Compare traditional machine learning approaches with deep learning architectures for MRI image classification.

### Dataset 2: LGG Segmentation Dataset

**Purpose:** Brain tumor region segmentation.

- 110 patients.
- 3,929 FLAIR MRI slices and corresponding segmentation masks.

**Model:** U-Net

**Objective:** Identify and segment suspected tumor regions at the pixel level.

**Evaluation metrics:**

- Dice Similarity Coefficient
- Intersection over Union (IoU)

### Dataset 3: BraTS 2020 Dataset

**Purpose:** Clinical report and medical text analysis.

The project uses the associated radiology-report data for clinical NLP experimentation.

**NLP tasks include:**

- Text preprocessing
- Tokenization
- Medical entity extraction
- Tumor-related finding identification
- Negation detection
- Comparison of clinical findings with image-based predictions

**Potential technologies:** NLTK, spaCy and transformer-based language models.

---

## 🏗️ 5. System Architecture

NeuroSCAN follows a sequential multimodal analysis pipeline.

```text
                  USER
                    |
                    v
             Upload MRI Scan
                    |
                    v
           INPUT VALIDATION
                    |
                    v
          MRI PREPROCESSING
                    |
          +---------+---------+
          |                   |
          v                   v
   CLASSIFICATION         SEGMENTATION
          |                   |
          v                   v
   ML / DL MODELS          U-NET
          |                   |
          v                   v
   Tumor Category        Tumor Mask
          |                   |
          +---------+---------+
                    |
                    v
             EXPLAINABLE AI
                    |
                 Grad-CAM
                    |
                    v
          CLINICAL NLP MODULE
                    |
                    v
          RADIOLOGY FINDINGS
                    |
                    v
           MULTIMODAL FUSION
                    |
          +---------+---------+
          |                   |
          v                   v
     CONSISTENCY          MISMATCH /
       CHECK              NEGATION CHECK
          |                   |
          +---------+---------+
                    |
                    v
            PIPELINE VALIDATION
                    |
                    v
            RESULTS DASHBOARD
```

The pipeline executes the configured models in a predefined sequence. Error handling and additional analysis decisions are governed by predefined conditions.

---

## 🤖 6. Machine Learning and Deep Learning Models

NeuroSCAN implements multiple approaches to evaluate classification performance.

### 6.1 Support Vector Machine (SVM)

SVM is used with Histogram of Oriented Gradients (HOG) features.

**Workflow:**

1. Extract image features using HOG.
2. Convert images into feature vectors.
3. Train an SVM classifier.
4. Predict the MRI category.

**Why SVM?**

It provides a traditional machine learning baseline for comparing image classification approaches.

### 6.2 Random Forest

Random Forest combines multiple decision trees to generate predictions.

It is used as another traditional ML baseline for evaluating classification performance.

### 6.3 XGBoost

XGBoost uses gradient-boosted decision trees to improve predictive performance through sequential learning.

It provides an additional comparison against SVM and Random Forest.

### 6.4 Artificial Neural Network (ANN)

An ANN/MLP learns nonlinear relationships between extracted image features and the target classes.

### 6.5 Convolutional Neural Network (CNN)

CNN automatically learns spatial features from MRI images.

Its convolutional layers capture patterns such as edges, shapes and more complex visual structures.

### 6.6 ResNet18

ResNet18 is a convolutional neural network architecture based on residual connections.

Residual connections help information and gradients flow through deeper networks
