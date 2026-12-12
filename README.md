# Pneumonia Detection Using Deep Learning

A medical imaging research project exploring convolutional neural networks, transfer learning, weighted ensemble classification and explainable AI for chest X-ray classification.

## Models

- Custom Convolutional Neural Network
- MobileNetV2
- DenseNet121
- Validation-optimized weighted ensemble

## Dataset

The project uses the publicly available Chest X-Ray Images (Pneumonia) dataset.

[Download Dataset](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)

The dataset is automatically downloaded using KaggleHub.

| Dataset Split | Images |
|---|---:|
| Training | 3,815 |
| Validation | 938 |
| Testing | 624 |

Exact duplicate and inferred filename-group overlap checks were performed during dataset preparation.

## Methodology

- Image preprocessing and augmentation
- Class-weighted training
- Transfer learning using pretrained ImageNet models
- Early stopping and learning rate scheduling
- Validation-based ensemble weight and decision threshold optimization
- Confusion matrix and ROC-AUC evaluation
- Grad-CAM explainability

## Results

| Model | Test Accuracy | F1 Score | ROC-AUC |
|---|---:|---:|---:|
| Custom CNN | 84.13% | 0.8853 | 0.9521 |
| MobileNetV2 | 84.46% | 0.8871 | 0.9434 |
| DenseNet121 | 87.02% | 0.9053 | 0.9568 |
| Ensemble | **87.66%** | **0.9089** | **0.9654** |

The weighted ensemble achieved 98.46% sensitivity and 69.66% specificity on the held-out test dataset.

## Ensemble Composition

- Custom CNN: 40%
- MobileNetV2: 20%
- DenseNet121: 40%

## Explainable AI

Grad-CAM is used to visualize regions contributing to DenseNet121's pneumonia-class prediction.

## Technologies

Python, TensorFlow, Keras, NumPy, Pandas, Scikit-learn, Matplotlib, Seaborn, KaggleHub and Google Colab.

## Running the Project

1. Clone this repository.
2. Open the notebook inside the notebooks directory in Google Colab.
3. Enable GPU acceleration.
4. Run the notebook cells sequentially.

## Limitations

This project is intended exclusively for educational research. The dataset is limited in population and source diversity, and filename-based group checks do not establish confirmed patient-level independence. External clinical validation has not been performed.

The model exhibits reduced specificity, and its prediction scores are not calibrated clinical probabilities. Grad-CAM visualizations do not establish clinically validated disease localization. Lung segmentation was not implemented.

This model must not be used for medical diagnosis.

## Dataset Reference

Kermany et al., Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning, 2018.

https://pubmed.ncbi.nlm.nih.gov/29474911/