import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle, class_weight
from datetime import datetime
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout, Bidirectional
from tensorflow.keras.callbacks import ModelCheckpoint, CSVLogger, EarlyStopping
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
from tensorflow.keras.utils import to_categorical

# Parameters
window_size = 50  # Ensure this is consistent between runs
x = '/Desktop/TESI/dataset/cairo/X.npy'
y = '/Desktop/TESI/dataset/cairo/Y.npy'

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

# Check if saved data exists
if os.path.exists(x):
    X = np.load(x)
    Y = np.load(y)
else:
    print('Saved data not found. Computing X and Y...')
    # Load and preprocess data
    

    # Create sequences using fixed window size
    X = []
    Y = []

    # Loop to create sequences
    for i in range(len(df_combined) - window_size + 1):
        window = df_combined.iloc[i:i + window_size]
        X.append(window[features].values)
        # Use the most frequent activity in the window as the label
        activity_counts = window['activity_encoded'].value_counts()
        most_common_activity = activity_counts.idxmax()
        Y.append(most_common_activity)

    X = np.array(X)
    Y = np.array(Y).astype(int)

    # Save the computed arrays
    np.save('/Desktop/TESI/dataset/cairo/X.npy', X)
    np.save('/Desktop/TESI/dataset/cairo/Y.npy', Y)

# Proceed with model training and evaluation


# Get number of unique activities
num_activities = len(np.unique(Y))

# Shuffle the sequences and labels together
from sklearn.utils import shuffle

X_shuffled, Y_shuffled = shuffle(X, Y, random_state=42)

# Perform a stratified split to ensure all classes are represented
from sklearn.model_selection import train_test_split

X_train_input, X_test_input, Y_train_int, Y_test_int = train_test_split(
    X_shuffled, Y_shuffled, test_size=0.2, random_state=42, stratify=Y_shuffled)

# Convert integer labels to one-hot encoding
Y_train = to_categorical(Y_train_int, num_classes=num_activities)
Y_test = to_categorical(Y_test_int, num_classes=num_activities)



# Build the model with Attention

# Define a custom Attention layer
class AttentionLayer(tf.keras.layers.Layer):
    def __init__(self, **kwargs):
        super(AttentionLayer, self).__init__(**kwargs)
    
    def build(self, input_shape):
        # input_shape: (batch_size, time_steps, features)
        self.W = self.add_weight(name='att_weight', shape=(input_shape[-1], 1),
                                 initializer='normal')
        self.b = self.add_weight(name='att_bias', shape=(input_shape[1], 1),
                                 initializer='zeros')
        super(AttentionLayer, self).build(input_shape)
    
    def call(self, inputs):
        # inputs: (batch_size, time_steps, features)
        e = tf.keras.backend.tanh(tf.keras.backend.dot(inputs, self.W) + self.b)
        e = tf.keras.backend.squeeze(e, axis=-1)  # (batch_size, time_steps)
        alpha = tf.keras.backend.softmax(e)  # (batch_size, time_steps)
        alpha = tf.keras.backend.expand_dims(alpha, axis=-1)  # (batch_size, time_steps, 1)
        context_vector = inputs * alpha  # (batch_size, time_steps, features)
        context_vector = tf.keras.backend.sum(context_vector, axis=1)  # (batch_size, features)
        return context_vector, alpha

# Build the model using Functional API
sequence_input = Input(shape=(X_train_input.shape[1], X_train_input.shape[2]))
lstm_out = Bidirectional(LSTM(64, return_sequences=True))(sequence_input)
dropout = Dropout(0.2)(lstm_out)
# Apply attention
context_vector, attention_weights = AttentionLayer()(dropout)
dense = Dense(64, activation='relu')(context_vector)
output = Dense(num_activities, activation='softmax')(dense)

model = Model(inputs=sequence_input, outputs=output)
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Print model summary
model.summary()

# Callbacks
early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
currenttime = datetime.utcnow().strftime('%Y%m%d-%H%M%S')
csv_logger = CSVLogger(
    'LSTM_with_Attention-' + "cairo" + '-' + str(currenttime) + '.csv')
model_checkpoint = ModelCheckpoint(
    'LSTM_with_Attention-' + "cairo" + '-' + str(currenttime) + '.h5',
    monitor='val_accuracy',
    save_best_only=True)

# Train the model
history = model.fit(
    X_train_input, Y_train,
    validation_split=0.2,  # Use a portion of the training data for validation
    epochs=20,
    batch_size=32,
    #class_weight=class_weights,
    verbose=1,
    callbacks=[early_stopping, csv_logger, model_checkpoint]
)
# Evaluate the model
scores = model.evaluate(X_test_input, Y_test, batch_size=32, verbose=1)
print(f'Test Accuracy: {scores[1] * 100:.2f}%')

# Generate predictions
Y_pred_probs = model.predict(X_test_input, batch_size=32)
Y_pred = np.argmax(Y_pred_probs, axis=1)
Y_test_labels = np.argmax(Y_test, axis=1)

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
sns.heatmap(conf_matrix, annot=True, fmt='d', xticklabels=activity_labels,
            yticklabels=activity_labels, cmap='flare')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.title('Confusion Matrix')

# Save confusion matrix to an image file
plt.savefig('confusion_matrix.png')
plt.close()

print('Metrics have been saved to files.')