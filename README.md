# Restoration of the saturated signal using self-supervised learning
Welcome to the repositary of my semestral thesis project, which deals with self-supervised training of a bias-free U-net model for audio declipping. The architecture follows https://arxiv.org/pdf/1505.04597 except the model consists of 5 convolution blocks in the encoder part and 5 up-convolution blocks in the decoder, while bias is not used. Hyperparameters for training were set according to https://arxiv.org/pdf/2602.22279 section 5.3.

> PODESTÁTOVÁ, Věra. Restoration of the saturated signal using self-supervised learning. Online, semestral Thesis. Michal ŠVENTO (supervisor). Brno: Brno University of Technology, Faculty of Electrical Engineering and Communication, 2026. Available at: https://www.vut.cz/en/students/final-thesis/detail/179816.

## Setup
This code was tested with Python 3.12 and PyTorch 2.13.
To install the requirements:
```
pip install -r requirements.txt
```
The dataset used for this code was [GTZAN](https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification). After adding it to the project folder make sure to set the path in `train.py` and `test.py`

## Training and testing
For training run `train.py`. Optionally adjust training run label in the same file according to your preference beforehand.


To evaluate the trained model, run `test.py`. Do not forget to set the path to the trained model. You may also adjust the label of the testing run.


