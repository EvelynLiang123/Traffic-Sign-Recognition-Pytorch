# Traffic Sign Recognition with PyTorch

## Project Overview

This project implements a Convolutional Neural Network
(CNN) for traffic sign classification using PyTorch.

It covers the machine learning workflow from dataset
preparation and image preprocessing to model training,
evaluation, visualization and image prediction.

This project was developed as part of a university
deep learning course.

## Technologies

- Python
- PyTorch
- Convolutional Neural Network (CNN)
- Anaconda
- Spyder

## Project Structure

| File | Description |
| --- | --- |
| 01_download_data.py | Dataset downloading |
| 02_prepare_data.py | Dataset preparation |
| 03_image_preprocessing.py | Image preprocessing |
| 04_cnn_model.py | CNN model definition |
| 05_train.py | Model training |
| 06_test_model.py | Model testing and evaluation |
| 07_training_plots.py | Training visualization |
| 08_confusion_matrix.py | Confusion matrix generation |
| 09_predict_image.py | Single-image prediction |
| traffic_sign_cnn.pth | Trained model weights |

## Project Workflow

1. Dataset acquisition
2. Data preparation
3. Image preprocessing
4. CNN model construction
5. Model training
6. Model evaluation
7. Performance visualization
8. Single-image prediction

## Experimental Results

### Training Accuracy

![Training Accuracy](training_accuracy.png)

### Training Loss

![Training Loss](training_loss.png)

### Confusion Matrix

![Confusion Matrix](confusion_matrix.png)

## Prediction Examples

### Correct Prediction

![Correct Prediction](prediction_right.png)

### Incorrect Prediction

![Incorrect Prediction](prediction_wrong.png)

Both successful and unsuccessful predictions are
included to demonstrate model performance and
limitations.

## Development Environment

- Python 3.12.14
- PyTorch 2.14.0 (CPU)
- Torchvision 0.29.1
- Conda environment: torch312
- Spyder IDE

The original Windows environment configuration is
provided in `environment.yml`.

## Dataset and Model

The trained model weights are included in this repository.

The original dataset is not included. Dataset downloading
and preparation scripts are provided separately.

## Future Improvements

- Optimize the CNN architecture.
- Explore additional data augmentation techniques.
- Improve classification accuracy.
- Develop an interactive prediction interface.
- Explore deployment on embedded and IoT devices.
