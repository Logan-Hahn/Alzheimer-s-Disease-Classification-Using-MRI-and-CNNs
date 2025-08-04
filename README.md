# Alzheimer's Disease Classification Using MRI and CNNs

**Author:** Logan Hahn  
**Course:** COMP 4531 - Deep Learning  
**Institution:** University of Denver

## Overview

This project focuses on building and evaluating convolutional neural network (CNN) models for classifying brain MRI images into four stages of Alzheimer’s disease: Non-Demented, Very Mild Demented, Mild Demented, and Moderate Demented. The objective is to support early diagnosis through automated image classification using deep learning.

---

## Table of Contents

- [Project Objective](#project-objective)
- [Dataset](#dataset)
- [Approach](#approach)
- [Results Summary](#results-summary)
- [Project Structure](#project-structure)
- [Key Files](#key-files)
- [How to Reproduce](#how-to-reproduce)
- [Conclusions](#conclusions)
- [License](#license)

---

## Project Objective

To evaluate and compare the effectiveness of self-built CNN architectures and pre-trained models for the task of multi-class classification of Alzheimer’s disease stages using MRI image data. The models aim to identify subtle structural patterns in the brain to improve diagnostic support tools.

---

## Dataset

- **Source:** [Kaggle - Alzheimer’s MRI Brain Scan Images (Augmented)](https://www.kaggle.com/datasets/vencerlanz09/alzheimers-mri-brain-scan-images-augmented/data)
- **Total Images:** 6,400+ MRI scans
- **Classes:**
  - **Non Demented**
  - **Very Mild Demented**
  - **Mild Demented**
  - **Moderate Demented**

> **Note:** The dataset is heavily imbalanced, with the majority of samples belonging to the "Non Demented" and "Very Mild Demented" categories.

---

## Approach

### Preprocessing
- Resized images to 128x128 pixels
- Normalized pixel values to [0, 1]
- Converted directory structure into labeled datasets using TensorFlow utilities
- Addressed class imbalance using:
  - `compute_class_weight` (for loss adjustment)
  - Focal loss (to reduce majority class dominance)

### Modeling Iterations
1. **Baseline CNN**
   - Shallow architecture with two Conv layers
   - Overfit to majority class, poor generalization
2. **Regularized CNN**
   - Data augmentation, dropout layers
   - Accuracy degraded, collapsed to majority prediction
3. **Deeper CNN + BatchNorm**
   - Three Conv blocks, batch normalization, tuned learning rate
   - Slight improvements; still failed on minority classes
4. **Focal Loss Integration**
   - Improved class sensitivity slightly
   - Still struggled with "Moderate Demented"
5. **Transfer Learning (MobileNetV2)**
   - Best performance overall
   - Non-zero predictions on "Mild Demented" class
   - Highest validation accuracy (~56%)

---

## Results Summary

| Model Variant         | Validation Accuracy | F1 (Minority Classes) | Notes |
|----------------------|---------------------|------------------------|-------|
| Baseline CNN         | ~54%                | 0.00                   | Overfit, ignored minority classes |
| Deeper CNN           | ~53%                | 0.38 (Very Mild)       | Better generalization |
| CNN + Focal Loss     | ~50%                | Slightly diversified predictions | Still weak on rare classes |
| **MobileNetV2**      | **~56%**            | **14% recall (Mild)**  | Best overall performance |

## Conclusions
Self-built CNNs struggled with overfitting and class imbalance.
Incremental improvements were achieved through deeper architectures and focal loss.
Pre-trained models like MobileNetV2 outperformed all custom-built models and offered better generalization on minority classes.
Key insight: Model performance is fundamentally limited by the quality and balance of available data.

---

## Project Structure

/alzheimers-mri-classification
│
├── notebooks/
│ └── DL_Final_Project_Code.ipynb # Final modeling notebook
│
├── report/
│ ├── DL Final Project Written Report.pdf # Detailed technical report
│ └── DL Final Project Pres..pptx # Slide presentation
│
├── README.md
├── requirements.txt # (Optional) Python dependencies

---

## Key Files

- `DL_Final_Project_Code.ipynb`: Full pipeline from data loading to model evaluation, including CNN training and MobileNetV2 implementation.
- `DL Final Project Written Report.pdf`: In-depth writeup covering problem background, methodology, analysis, and lessons learned.
- `DL Final Project Pres..pptx`: Visual summary of the project and outcomes.

---

## How to Reproduce

1. Download the dataset from [Kaggle](https://www.kaggle.com/datasets/vencerlanz09/alzheimers-mri-brain-scan-images-augmented/data).
2. Unzip and structure the dataset into train/test folders per class.
3. Clone this repository.

