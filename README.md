**🌟 Overview**
This project explores Human Activity Recognition (HAR) using sensory data from a smart home environment, specifically the CASAS Cairo Dataset. We implement and compare three distinct Deep Learning architectures—LSTM (Long Short-Term Memory), CNN (Convolutional Neural Network), and a sophisticated Bi-LSTM with Attention Mechanism—to evaluate their performance in recognizing complex, sequential human activities.

The primary goal is to demonstrate the advantages of incorporating the Attention Mechanism in recurrent neural networks for time series analysis, specifically focusing on improved performance and model interpretability.


**🚀 Key Features**

Comparative Analysis: Systematic comparison of LSTM, CNN, and Bi-LSTM with Attention models on HAR task.

Attention Mechanism Implementation: Implementation of a custom Attention Layer to weigh the importance of different timestamps within sensor sequences.

Data Preprocessing: Robust preprocessing pipeline including:

Time-series segmentation.

Separate handling and encoding of motion and temperature sensor data.

Normalization of numerical features.

Activity Mapping for Imbalance: Utilized activity mapping to mitigate dataset imbalance (as seen in the initial LSTM results), leading to more reliable classification metrics.

Interpretability: Visualization of Attention Weights to explain which sensor events the model prioritized when making a prediction.





