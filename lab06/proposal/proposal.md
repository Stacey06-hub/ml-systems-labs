Individual Machine Learning Systems Project Proposal

Project Title: Forex Time-Series Anomaly Detection Using Deep Learning

Student Name: Stacey Mufaro Nyirenda

Student ID: 73505

1. Problem Statement

The Forex market is always changing. Currency prices can sometimes show unusual movements, such as sudden increases, sharp drops or periods of high price changes. These movements can be difficult to identify because normal market behaviour also changes over time.

This project aims to build a deep learning system that learns normal currency price movements and detects unusual changes. The system will use a Temporal Convolutional Autoencoder to study past price patterns and identify movements that are different from normal behaviour.

2. Dataset and ML Pipeline

Historical Forex data will be collected from Dukascopy. The project will focus on three currency pairs: EUR/USD, GBP/USD and USD/JPY.

The data will include timestamps, opening prices, highest prices, lowest prices, closing prices and tick volume.

The data will first be cleaned and prepared for training. New features, such as percentage price changes and rolling volatility, will be created to help the model understand how prices change over time.

The data will then be scaled and divided into small time-series windows. It will be split into training, validation and testing sets in time order to avoid using future data when training the model.

Artificial unusual price movements will also be added to some data so that the system can be tested on examples of both normal and unusual behaviour.

3. Model Development and Evaluation

A Temporal Convolutional Autoencoder will be built using PyTorch. The model will learn normal Forex price patterns and try to recreate the data it receives.

When the model finds a pattern that is very different from what it has learned, its reconstruction error will be higher. This error will be used to help identify possible unusual market movements.

A detection threshold will be selected using the validation data.

The model will be evaluated using precision, recall, F1-score, false positive rate and reconstruction error. The target is to achieve an F1-score of at least 0.80 on the test data containing controlled artificial anomalies.

4. Deployment Constraints

The system should be able to run on a normal computer without expensive hardware.

Data processing time will measure how long it takes to collect and prepare the Forex data. Inference time will measure how long the trained model takes to check one input window for unusual patterns.

The initial target is for the model to make a prediction within approximately 50 milliseconds per input window on the selected CPU. The model size target is approximately 5 MB or less, where possible.

Memory usage and processing time will also be monitored.

5. Planned Optimisation

Different methods will be tested to make the model faster and smaller while keeping its performance as good as possible.

Hyperparameter tuning will involve testing different learning rates, batch sizes and model settings to find a good configuration.

Pruning will be used to remove less important parts of the model. The model will then be trained again briefly to help maintain its performance.

Quantisation will be tested to reduce the size of the model and make it use fewer computer resources.

Knowledge distillation will also be explored. This involves training a smaller model to learn from a larger model so that it can give similar results while using fewer resources.

MLflow will be used to record experiments and save model checkpoints. The original model and improved versions will be compared using F1-score, prediction time, memory usage and model size.

6. Expected Outcome

The expected outcome is a working machine learning system that can process Forex data, learn normal price patterns and identify possible unusual movements.

The project will demonstrate important Machine Learning Systems skills, including data preparation, feature creation, model training, testing, prediction, experiment tracking and model optimisation.

References

1. Dukascopy Historical Data: https://www.dukascopy.com/swiss/english/marketwatch/historical/

2. Dukascopy-node Documentation: https://github.com/Leo4815162342/dukascopy-node

3. PyTorch Documentation: https://pytorch.org/docs/stable/index.html

4. MLflow Documentation: https://mlflow.org/docs/latest/index.html