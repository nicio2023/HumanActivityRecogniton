import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle, class_weight
from datetime import datetime
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout, Bidirectional
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import load_model

# Define your custom AttentionLayer class
class AttentionLayer(tf.keras.layers.Layer):
    def __init__(self, **kwargs):
        super(AttentionLayer, self).__init__(**kwargs)
    
    def build(self, input_shape):
        # input_shape: (batch_size, time_steps, features)
        self.W = self.add_weight(
            name='att_weight', shape=(input_shape[-1], 1),
            initializer='normal', trainable=True)
        self.b = self.add_weight(
            name='att_bias', shape=(input_shape[1], 1),
            initializer='zeros', trainable=True)
        super(AttentionLayer, self).build(input_shape)
    
    def call(self, inputs):
        # inputs shape: (batch_size, time_steps, features)
        e = tf.keras.backend.dot(inputs, self.W) + self.b  # (batch_size, time_steps, 1)
        e = tf.keras.backend.tanh(e)
        e = tf.keras.backend.squeeze(e, axis=-1)  # (batch_size, time_steps)
        alpha = tf.keras.backend.softmax(e)  # (batch_size, time_steps)
        alpha_expanded = tf.keras.backend.expand_dims(alpha, axis=-1)  # (batch_size, time_steps, 1)
        context_vector = inputs * alpha_expanded  # (batch_size, time_steps, features)
        context_vector = tf.keras.backend.sum(context_vector, axis=1)  # (batch_size, features)
        return context_vector, alpha  # Return both context_vector and attention weights

# Load the saved data arrays
x = '/Desktop/TESI/dataset/cairo/X.npy'
y = '/Desktop/TESI/dataset/cairo/Y.npy'

X = np.load(x)
Y = np.load(y)
print(len(X[0]))


# Shuffle and split the data
X_shuffled, Y_shuffled = shuffle(X, Y, random_state=42)
X_train_input, X_test_input, Y_train_int, Y_test_int = train_test_split(
    X_shuffled, Y_shuffled, test_size=0.2, random_state=42, stratify=Y_shuffled)

# Convert labels to one-hot encoding
num_activities = len(np.unique(Y))
Y_test = to_categorical(Y_test_int, num_classes=num_activities)

# Define the model architecture
sequence_input = Input(shape=(X_train_input.shape[1], X_train_input.shape[2]), name='sequence_input')
lstm_out = Bidirectional(LSTM(64, return_sequences=True), name='bidirectional_lstm')(sequence_input)
dropout = Dropout(0.2, name='dropout')(lstm_out)
# Apply attention and unpack outputs
context_vector, attention_weights = AttentionLayer(name='attention_layer')(dropout)
dense = Dense(64, activation='relu', name='dense_layer')(context_vector)
output = Dense(num_activities, activation='softmax', name='output_layer')(dense)

# Create the model
model = Model(inputs=sequence_input, outputs=output)

# Load the saved weights into the model
model.load_weights('/source/prodigy-llama3/cairo/LSTM_with_Attention-cairo-20241124-002501.h5')

# Compile the model (necessary before evaluation)
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Evaluate the model
scores = model.evaluate(X_test_input, Y_test, batch_size=32, verbose=1)
print(f'Test Accuracy: {scores[1] * 100:.2f}%')

# Create a new model that outputs both predictions and attention weights
model_with_attention = Model(inputs=model.input, outputs=[model.output, model.get_layer('attention_layer').output[1]])

# Generate predictions and get attention weights
Y_pred_probs, attention_weights_values = model_with_attention.predict(X_test_input, batch_size=32)
Y_pred = np.argmax(Y_pred_probs, axis=1)
Y_test_labels = np.argmax(Y_test, axis=1)

# Load the activity_encoder
def load_casas_dataset(filepath):
    data = []
    current_activity = 'other'  # Start with 'other'

    with open(filepath, 'r') as f:
        for line in f:
            parts = line.strip().split()
            timestamp = " ".join(parts[:2])
            sensor = parts[2]
            sensor_value = parts[3]
            # Check if there are activity annotations in the line
            if len(parts) > 4:
                activity_info = " ".join(parts[4:])
                if 'begin' in activity_info:
                    current_activity = activity_info.replace(' begin', '')
                elif 'end' in activity_info:
                    current_activity = 'other'
            data.append([timestamp, sensor, sensor_value, current_activity])

    return pd.DataFrame(data, columns=['timestamp', 'sensor', 'sensor_value', 'activity'])

# Load the dataset
df = load_casas_dataset('cairo.txt')

# Convert timestamp to datetime and then to seconds since epoch
df['timestamp'] = pd.to_datetime(df['timestamp'])
df['timestamp'] = df['timestamp'].astype(np.int64) / 10**9  # Convert to seconds

# Separate temperature and motion sensors
temp_df = df[df['sensor'].str.startswith('T')].copy()
move_df = df[df['sensor'].str.startswith('M')].copy()

# Map 'ON' and 'OFF' to 1 and 0 in motion sensors
move_df['sensor_value_numeric'] = move_df['sensor_value'].map({'ON': 1, 'OFF': 0})

# Normalize temperature sensor values
scaler_temp = StandardScaler()
temp_df['sensor_value_numeric'] = scaler_temp.fit_transform(temp_df[['sensor_value']].astype(float))

# Combine sensor and activity data for consistent encoding
combined_sensors = pd.concat([move_df['sensor'], temp_df['sensor']])
combined_activities = pd.concat([move_df['activity'], temp_df['activity']])

# Fit LabelEncoders on combined data
sensor_encoder = LabelEncoder()
sensor_encoder.fit(combined_sensors)
activity_encoder = LabelEncoder()
activity_encoder.fit(combined_activities)

# Apply the encoders
move_df['sensor_encoded'] = sensor_encoder.transform(move_df['sensor'])
temp_df['sensor_encoded'] = sensor_encoder.transform(temp_df['sensor'])
move_df['activity_encoded'] = activity_encoder.transform(move_df['activity'])
temp_df['activity_encoded'] = activity_encoder.transform(temp_df['activity'])

# Combine the dataframes
df_combined = pd.concat([
    temp_df[['timestamp', 'sensor_encoded', 'sensor_value_numeric', 'activity_encoded']],
    move_df[['timestamp', 'sensor_encoded', 'sensor_value_numeric', 'activity_encoded']]
], axis=0)

# Sort by timestamp
df_combined.sort_values('timestamp', inplace=True)

# Reset index after sorting
df_combined.reset_index(drop=True, inplace=True)

# Convert timestamp back to datetime for feature extraction
df_combined['timestamp_dt'] = pd.to_datetime(df_combined['timestamp'], unit='s')

# Extract temporal features
df_combined['hour'] = df_combined['timestamp_dt'].dt.hour / 23.0  # Normalize hour
df_combined['minute'] = df_combined['timestamp_dt'].dt.minute / 59.0  # Normalize minute
df_combined['second'] = df_combined['timestamp_dt'].dt.second / 59.0  # Normalize second

# Define features to be used
features = ['sensor_encoded', 'sensor_value_numeric', 'hour', 'minute', 'second']
activity_labels = activity_encoder.inverse_transform(np.arange(num_activities))

# Classification report
report = classification_report(Y_test_labels, Y_pred, target_names=activity_labels)
print('Classification Report:')
print(report)

# Save classification report to a text file
with open('classification_report.txt', 'w') as f:
    f.write('Classification Report:\n')
    f.write(report)

# Confusion matrix
conf_matrix = confusion_matrix(Y_test_labels, Y_pred)
with open('confusion_matrix.txt', 'w') as f:
    f.write('Confusion Matrix:\n')
    # Write header
    f.write('\t' + '\t'.join(activity_labels) + '\n')
    for i, row in enumerate(conf_matrix):
        f.write(activity_labels[i] + '\t' + '\t'.join(map(str, row)) + '\n')

# Plot confusion matrix
plt.figure(figsize=(12, 10))
sns.heatmap(conf_matrix, annot=True, fmt='.2f', xticklabels=activity_labels,
            yticklabels=activity_labels, cmap='YlGnBu', annot_kws={"size": 12})
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.title('Confusion Matrix')

# Save confusion matrix to an image file
plt.savefig('confusion_matrix.png')
plt.close()

conf_matrix_normalized = conf_matrix.astype('float') / conf_matrix.sum(axis=1)[:, np.newaxis]
plt.figure(figsize=(12, 10))
sns.heatmap(conf_matrix_normalized, annot=True, fmt='.2f', xticklabels=activity_labels,
            yticklabels=activity_labels, cmap='YlGnBu', annot_kws={"size": 12})
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.title('Normalized Confusion Matrix')
plt.tight_layout()
plt.savefig('normalized_confusion_matrix.png')
plt.close()

print('Metrics have been saved to files.')

# Plot the Attention Weights for sample sequences
# Create a new model that outputs the attention weights
attention_model = Model(inputs=model.input, outputs=attention_weights)

# Get attention weights for the test set
attention_weights_values = attention_model.predict(X_test_input, batch_size=32)
print("attention_weights_values len\t\t", len(attention_weights_values))
# Plot attention weights for the first 5 samples
for sample_index in range(10):
    sample_attention_weights = attention_weights_values[sample_index].flatten()
    sample_sequence = X_test_input[sample_index]
    with open(f'sample_sequence{sample_index}.txt', 'w') as f:
        f.write(str(sample_sequence))
    with open(f'sample_attention_weights{sample_index}.txt', 'w') as f:
        f.write(str(sample_attention_weights))

    # For better visualization, you may want to plot the sensor values along with attention weights
    time_steps = range(len(sample_attention_weights))

    plt.figure(figsize=(12, 6))
    plt.bar(time_steps, sample_attention_weights, color='salmon', alpha=0.6)
    plt.xlabel('Time Step')
    plt.ylabel('Attention Weight')
    plt.title(f'Attention Weights for Sample {sample_index} - True Label: {activity_labels[Y_test_labels[sample_index]]}, Predicted Label: {activity_labels[Y_pred[sample_index]]}')
    plt.tight_layout()
    plt.savefig(f'attention_weights_sample_{sample_index}.png')
    plt.close()

print('Attention weights plots have been saved.')
