🌟 Overview
This project explores Human Activity Recognition (HAR) using sensory data from a smart home environment, specifically the CASAS Cairo Dataset. We implement and compare three distinct Deep Learning architectures—LSTM (Long Short-Term Memory), CNN (Convolutional Neural Network), and a sophisticated Bi-LSTM with Attention Mechanism—to evaluate their performance in recognizing complex, sequential human activities.

The primary goal is to demonstrate the advantages of incorporating the Attention Mechanism in recurrent neural networks for time series analysis, specifically focusing on improved performance and model interpretability.

🚀 Key Features
Comparative Analysis: Systematic comparison of LSTM, CNN, and Bi-LSTM with Attention models on HAR task.

Attention Mechanism Implementation: Implementation of a custom Attention Layer to weigh the importance of different timestamps within sensor sequences.

Data Preprocessing: Robust preprocessing pipeline including:

Time-series segmentation.

Separate handling and encoding of motion and temperature sensor data.

Normalization of numerical features.

Activity Mapping for Imbalance: Utilized activity mapping to mitigate dataset imbalance (as seen in the initial LSTM results), leading to more reliable classification metrics.

Interpretability: Visualization of Attention Weights to explain which sensor events the model prioritized when making a prediction.

💡 Motivations & Contributions
The motivation stems from the challenges of analyzing complex, long-term temporal dependencies in raw, noisy sensor data.

Key Contributions:

Systematic Performance Evaluation of modern neural network architectures (LSTM, CNN, Bi-LSTM + Attention) for Human Activity Recognition.

Demonstration of superior performance in key classification metrics (Precision, Recall, F1-Score) achieved by the Bi-LSTM with Attention model, particularly for minority classes.

Enhancement of model interpretability through the visualization of attention weights, offering insights into temporal feature relevance.

🛠️ Project Structure & Approach
The project is structured around three main experimental approaches:

1. Simple LSTM with Time Sequences

Goal: Establish a baseline model for handling sequential data.

Observation: Performance was heavily skewed due to significant dataset imbalance, particularly the 'Other' class.

2. Activity Mapping (LSTM and CNN Comparison)

Goal: Mitigate data imbalance by mapping the original 14 detailed activities into 4 aggregated categories: Other, Activity, Night, and Eat.

Result: The CNN showed slightly better performance than the basic LSTM in this setup, suggesting the mapped activities emphasized local, static patterns over long-term temporal dependencies.

3. Bi-LSTM with Attention Mechanism

Goal: Leverage a more advanced recurrent architecture with the ability to dynamically weigh input features over time.

Architecture: Input → Bidirectional LSTM → Dropout → AttentionLayer → Dense → Output.

Result: This approach yielded the most significant performance improvement and provided critical interpretability through attention weights visualization.

🗃️ Datasets
The project utilizes the Cairo Dataset from the CASAS (Center for Advanced Studies in Adaptive Systems) smart home collection, which includes streams of:

Motion Sensors (Mxx): Recording ON/OFF events.

Temperature Sensors (Txx): Recording numerical temperature values.

Activity Annotations: Original 14 daily activities (e.g., Breakfast, R2 take medicine).

📊 Results Summary
The Bi-LSTM with Attention Mechanism provided the best overall performance, confirming the hypothesis that dynamically weighted temporal dependencies are crucial for HAR tasks in complex, unstructured environments.

Metric (Weighted Avg)	Simple LSTM	Bi-LSTM + Attention
Accuracy	84%	91%
Precision	83%	91%
F1-Score	82%	91%


That's a fantastic project! Analyzing human activity data from smart homes with advanced neural networks like Bi-LSTM with Attention is cutting-edge.

Here is a professionally structured README for your project, ready for a repository like GitHub.

Human Activity Recognition in Smart Homes: A Comparative Study with Neural Networks (HAR-NN-CASAS)
🌟 Overview
This project explores Human Activity Recognition (HAR) using sensory data from a smart home environment, specifically the CASAS Cairo Dataset. We implement and compare three distinct Deep Learning architectures—LSTM (Long Short-Term Memory), CNN (Convolutional Neural Network), and a sophisticated Bi-LSTM with Attention Mechanism—to evaluate their performance in recognizing complex, sequential human activities.

The primary goal is to demonstrate the advantages of incorporating the Attention Mechanism in recurrent neural networks for time series analysis, specifically focusing on improved performance and model interpretability.

🚀 Key Features
Comparative Analysis: Systematic comparison of LSTM, CNN, and Bi-LSTM with Attention models on HAR task.

Attention Mechanism Implementation: Implementation of a custom Attention Layer to weigh the importance of different timestamps within sensor sequences.

Data Preprocessing: Robust preprocessing pipeline including:

Time-series segmentation.

Separate handling and encoding of motion and temperature sensor data.

Normalization of numerical features.

Activity Mapping for Imbalance: Utilized activity mapping to mitigate dataset imbalance (as seen in the initial LSTM results), leading to more reliable classification metrics.

Interpretability: Visualization of Attention Weights to explain which sensor events the model prioritized when making a prediction.

💡 Motivations & Contributions
The motivation stems from the challenges of analyzing complex, long-term temporal dependencies in raw, noisy sensor data.

Key Contributions:

Systematic Performance Evaluation of modern neural network architectures (LSTM, CNN, Bi-LSTM + Attention) for Human Activity Recognition.

Demonstration of superior performance in key classification metrics (Precision, Recall, F1-Score) achieved by the Bi-LSTM with Attention model, particularly for minority classes.

Enhancement of model interpretability through the visualization of attention weights, offering insights into temporal feature relevance.

🛠️ Project Structure & Approach
The project is structured around three main experimental approaches:

1. Simple LSTM with Time Sequences

Goal: Establish a baseline model for handling sequential data.

Observation: Performance was heavily skewed due to significant dataset imbalance, particularly the 'Other' class.

2. Activity Mapping (LSTM and CNN Comparison)

Goal: Mitigate data imbalance by mapping the original 14 detailed activities into 4 aggregated categories: Other, Activity, Night, and Eat.

Result: The CNN showed slightly better performance than the basic LSTM in this setup, suggesting the mapped activities emphasized local, static patterns over long-term temporal dependencies.

3. Bi-LSTM with Attention Mechanism

Goal: Leverage a more advanced recurrent architecture with the ability to dynamically weigh input features over time.

Architecture: Input → Bidirectional LSTM → Dropout → AttentionLayer → Dense → Output.

Result: This approach yielded the most significant performance improvement and provided critical interpretability through attention weights visualization.

🗃️ Datasets
The project utilizes the Cairo Dataset from the CASAS (Center for Advanced Studies in Adaptive Systems) smart home collection, which includes streams of:

Motion Sensors (Mxx): Recording ON/OFF events.

Temperature Sensors (Txx): Recording numerical temperature values.

Activity Annotations: Original 14 daily activities (e.g., Breakfast, R2 take medicine).

📊 Results Summary
The Bi-LSTM with Attention Mechanism provided the best overall performance, confirming the hypothesis that dynamically weighted temporal dependencies are crucial for HAR tasks in complex, unstructured environments.

(Detailed metrics, per-class performance, and Confusion Matrices are available in the attached notebooks and project thesis.)

⚙️ Dependencies
The project uses common Python libraries for data science and deep learning:

numpy

pandas

scikit-learn (sklearn)

tensorflow/keras (for building and training the neural networks)

matplotlib

seaborn

📝 Future Work
Testing the generalizability of the proposed model on other CASAS datasets.

Exploring techniques for computational efficiency optimization (e.g., model quantization).

Implementing more recent Transformer-based architectures that combine convolution and attention for time-series.
