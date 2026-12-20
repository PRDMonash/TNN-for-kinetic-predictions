# TNN training for predicting kp and kt based on conversion and Mn profiles
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, PowerTransformer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import tensorflow as tf
from tensorflow.keras.layers import Dense, Dropout, MultiHeadAttention, LayerNormalization, Input, Layer
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
import matplotlib.pyplot as plt
from tensorflow.keras.utils import Sequence
import joblib
from docx import Document
from datetime import datetime
from tensorflow.keras.losses import MeanAbsoluteError
import pickle
import seaborn as sns
from tensorflow.keras.regularizers import l1, l2
from tensorflow.keras.callbacks import ReduceLROnPlateau
import threading
import sys
import time
from tensorflow.keras.callbacks import Callback

# Get the directory of the current script
current_directory = os.path.dirname(os.path.abspath(__file__))
current_date = datetime.now().strftime("%Y-%m-%d")

# Load and prepare data
files = [
    os.path.join(current_directory, 'DATA17.csv'),
    os.path.join(current_directory, 'DATA18.csv'),
    os.path.join(current_directory, 'DATA19.csv'),
    os.path.join(current_directory, 'DATA20.csv'),
    os.path.join(current_directory, 'DATA21.csv'),
    os.path.join(current_directory, 'DATA22.csv'),
    os.path.join(current_directory, 'DATA1.csv'),
    os.path.join(current_directory, 'DATA2.csv'),
    os.path.join(current_directory, 'DATA3.csv'),
    os.path.join(current_directory, 'DATA4.csv'),
    os.path.join(current_directory, 'DATA5.csv'),
    os.path.join(current_directory, 'DATA6.csv'),
    os.path.join(current_directory, 'DATA7.csv'),
    os.path.join(current_directory, 'DATA8.csv'),
    os.path.join(current_directory, 'DATA9.csv'),
    os.path.join(current_directory, 'DATA10.csv'),
    os.path.join(current_directory, 'DATA11.csv'),
    os.path.join(current_directory, 'DATA12.csv'),
    os.path.join(current_directory, 'DATA13.csv'),
    os.path.join(current_directory, 'DATA14.csv'),
    os.path.join(current_directory, 'DATA15.csv'),
    os.path.join(current_directory, 'DATA16.csv')
]
data_list = []
for file in files:
    if os.path.exists(file):
        data_list.append(pd.read_csv(file))
    else:
        print(f"File not found: {file}")

if not data_list:
    raise ValueError("No valid data files found. Please check file paths.")

#Cleaning Data
combined_data = pd.concat(data_list, ignore_index=True).fillna(0)
print(f"Total rows in combined data (before removing duplicates): {len(combined_data)}")
combined_data = combined_data.drop_duplicates(keep='first').reset_index(drop=True)
print(f"Total rows in combined data (after removing duplicates): {len(combined_data)}")
combined_data = combined_data[(combined_data != 0).all(axis=1)]
print(f"Total rows in combined data (after removing zeros): {len(combined_data)}")

# Feature Engineering
combined_data['conv_per_timestep'] = combined_data['Conversion'] / (combined_data['Timestep'] + 1e-10)
combined_data['Mn_per_timestep'] = combined_data['Mn'] / (combined_data['Timestep'] + 1e-10)
combined_data['conv_Mn_interaction'] = combined_data['Conversion'] * combined_data['Mn']
combined_data['Mn_per_conv'] = combined_data['Mn'] / (combined_data['Conversion'] + 1e-10)

# Feature and target variables
X = combined_data[[
    'Timestep', 'Conversion', 'Mn', 
    'conv_per_timestep', 'Mn_per_timestep', 
    'conv_Mn_interaction', 'Mn_per_conv'
]].values
y = combined_data[['kt', 'kp']].values

# Add group IDs for grouped splitting
combined_data['group_id'] = combined_data[['kt', 'kp']].apply(tuple, axis=1)

# Split data into train and test sets based on groups
splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
groups = combined_data['group_id']

for train_idx, test_idx in splitter.split(combined_data, groups=groups):
    train_data = combined_data.iloc[train_idx]
    test_data = combined_data.iloc[test_idx]

# Split the train data into training and validation sets
splitter_val = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
for train_sub_idx, val_idx in splitter_val.split(train_data, groups=train_data['group_id']):
    train_data_final = train_data.iloc[train_sub_idx]
    val_data = train_data.iloc[val_idx]

# Final splits for model
X_train = train_data_final[[
    'Timestep', 'Conversion', 'Mn', 
    'conv_per_timestep', 'Mn_per_timestep', 
    'conv_Mn_interaction', 'Mn_per_conv'
]].values
y_train = train_data_final[['kt', 'kp']].values
X_val = val_data[[
    'Timestep', 'Conversion', 'Mn', 
    'conv_per_timestep', 'Mn_per_timestep', 
    'conv_Mn_interaction', 'Mn_per_conv'
]].values
y_val = val_data[['kt', 'kp']].values
X_test = test_data[[
    'Timestep', 'Conversion', 'Mn', 
    'conv_per_timestep', 'Mn_per_timestep', 
    'conv_Mn_interaction', 'Mn_per_conv'
]].values
y_test = test_data[['kt', 'kp']].values

y_train_log = np.log10(y_train)
y_val_log = np.log10(y_val)
y_test_log = np.log10(y_test)

# Initialize scaled targets with the same shape as y
X_train_scaled = np.zeros_like(X_train)
X_val_scaled = np.zeros_like(X_val)
X_test_scaled = np.zeros_like(X_test)
y_train_scaled = np.zeros_like(y_train_log)
y_val_scaled = np.zeros_like(y_val_log)
y_test_scaled = np.zeros_like(y_test_log)

# Scale data
scaler_t = MinMaxScaler()
scaler_conv = MinMaxScaler()
scaler_Mn = MinMaxScaler()
scaler_conv_per_timestep = MinMaxScaler()
scaler_Mn_per_timestep = MinMaxScaler()
scaler_conv_Mn_interaction = MinMaxScaler()
scaler_Mn_per_conv = MinMaxScaler()
scaler_kt = StandardScaler()
scaler_kp = StandardScaler()

# Fit and transform training data
X_train_scaled[:, 0] = scaler_t.fit_transform(X_train[:, 0].reshape(-1, 1)).flatten()
X_train_scaled[:, 1] = scaler_conv.fit_transform(X_train[:, 1].reshape(-1, 1)).flatten()
X_train_scaled[:, 2] = scaler_Mn.fit_transform(X_train[:, 2].reshape(-1, 1)).flatten()
X_train_scaled[:, 3] = scaler_conv_per_timestep.fit_transform(X_train[:, 3].reshape(-1, 1)).flatten()
X_train_scaled[:, 4] = scaler_Mn_per_timestep.fit_transform(X_train[:, 4].reshape(-1, 1)).flatten()
X_train_scaled[:, 5] = scaler_conv_Mn_interaction.fit_transform(X_train[:, 5].reshape(-1, 1)).flatten()
X_train_scaled[:, 6] = scaler_Mn_per_conv.fit_transform(X_train[:, 6].reshape(-1, 1)).flatten()
y_train_scaled[:, 0] = scaler_kt.fit_transform(y_train_log[:, 0].reshape(-1, 1)).flatten()
y_train_scaled[:, 1] = scaler_kp.fit_transform(y_train_log[:, 1].reshape(-1, 1)).flatten()

# Save the scalers to disk
joblib.dump(scaler_t, os.path.join(current_directory, 'TNN2_scaler_t.pkl'))
joblib.dump(scaler_conv, os.path.join(current_directory, 'TNN2_scaler_conv.pkl'))
joblib.dump(scaler_Mn, os.path.join(current_directory, 'TNN2_scaler_Mn.pkl'))
joblib.dump(scaler_conv_per_timestep, os.path.join(current_directory, 'TNN2_scaler_conv_per_timestep.pkl'))
joblib.dump(scaler_Mn_per_timestep, os.path.join(current_directory, 'TNN2_scaler_Mn_per_timestep.pkl'))
joblib.dump(scaler_conv_Mn_interaction, os.path.join(current_directory, 'TNN2_scaler_conv_Mn_interaction.pkl'))
joblib.dump(scaler_Mn_per_conv, os.path.join(current_directory, 'TNN2_scaler_Mn_per_conv.pkl'))
joblib.dump(scaler_kt, os.path.join(current_directory, 'TNN2_scaler_kt.pkl'))
joblib.dump(scaler_kp, os.path.join(current_directory, 'TNN2_scaler_kp.pkl'))

X_val_scaled[:, 0] = scaler_t.transform(X_val[:, 0].reshape(-1, 1)).flatten()
X_val_scaled[:, 1] = scaler_conv.transform(X_val[:, 1].reshape(-1, 1)).flatten()
X_val_scaled[:, 2] = scaler_Mn.transform(X_val[:, 2].reshape(-1, 1)).flatten()
X_val_scaled[:, 3] = scaler_conv_per_timestep.transform(X_val[:, 3].reshape(-1, 1)).flatten()
X_val_scaled[:, 4] = scaler_Mn_per_timestep.transform(X_val[:, 4].reshape(-1, 1)).flatten()
X_val_scaled[:, 5] = scaler_conv_Mn_interaction.transform(X_val[:, 5].reshape(-1, 1)).flatten()
X_val_scaled[:, 6] = scaler_Mn_per_conv.transform(X_val[:, 6].reshape(-1, 1)).flatten()
y_val_scaled[:, 0] = scaler_kt.transform(y_val_log[:, 0].reshape(-1, 1)).flatten()
y_val_scaled[:, 1] = scaler_kp.transform(y_val_log[:, 1].reshape(-1, 1)).flatten()

X_test_scaled[:, 0] = scaler_t.transform(X_test[:, 0].reshape(-1, 1)).flatten()
X_test_scaled[:, 1] = scaler_conv.transform(X_test[:, 1].reshape(-1, 1)).flatten()
X_test_scaled[:, 2] = scaler_Mn.transform(X_test[:, 2].reshape(-1, 1)).flatten()
X_test_scaled[:, 3] = scaler_conv_per_timestep.transform(X_test[:, 3].reshape(-1, 1)).flatten()
X_test_scaled[:, 4] = scaler_Mn_per_timestep.transform(X_test[:, 4].reshape(-1, 1)).flatten()
X_test_scaled[:, 5] = scaler_conv_Mn_interaction.transform(X_test[:, 5].reshape(-1, 1)).flatten()
X_test_scaled[:, 6] = scaler_Mn_per_conv.transform(X_test[:, 6].reshape(-1, 1)).flatten()
y_test_scaled[:, 0] = scaler_kt.transform(y_test_log[:, 0].reshape(-1, 1)).flatten()
y_test_scaled[:, 1] = scaler_kp.transform(y_test_log[:, 1].reshape(-1, 1)).flatten()

#Defining Encoder Layer
@tf.keras.utils.register_keras_serializable()
class Encoder(Layer):
    def __init__(self, ff_dim, num_heads, num_blocks, l2_lambda=0.001, **kwargs):
        super(Encoder, self).__init__(**kwargs)
        self.num_blocks = num_blocks
        self.attention_layers = [
            MultiHeadAttention(num_heads=num_heads, key_dim=ff_dim) for _ in range(num_blocks)
        ]
        self.ffn_layers = [
            Dense(ff_dim, activation="relu", kernel_regularizer=l2(l2_lambda)) for _ in range(num_blocks)
        ]
        self.layer_norms_1 = [LayerNormalization() for _ in range(num_blocks)]
        self.layer_norms_2 = [LayerNormalization() for _ in range(num_blocks)]
        self.dense_proj = Dense(ff_dim, activation="relu", kernel_regularizer=l2(l2_lambda))

    def call(self, inputs):
        x = self.dense_proj(inputs)
        x = tf.expand_dims(x, axis=1)  
        for i in range(self.num_blocks):
            attn_output = self.attention_layers[i](x, x)
            x = self.layer_norms_1[i](x + attn_output)
            ffn_output = self.ffn_layers[i](x)
            x = self.layer_norms_2[i](x + ffn_output)
        return x

    def get_config(self):
        config = super(Encoder, self).get_config()
        config.update({
            "ff_dim": self.dense_proj.units,
            "num_heads": len(self.attention_layers),
            "num_blocks": self.num_blocks
        })
        return config

#Defining Decoder Layer
@tf.keras.utils.register_keras_serializable()
class Decoder(Layer):
    def __init__(self, ff_dim, num_heads, num_blocks, output_dim, l1_lambda=0.05, dropout_rate=0.16, **kwargs):
        super(Decoder, self).__init__(**kwargs)
        self.num_blocks = num_blocks
        self.attention_layers_self = [
            MultiHeadAttention(num_heads=num_heads, key_dim=ff_dim) for _ in range(num_blocks)
        ]
        self.attention_layers_cross = [
            MultiHeadAttention(num_heads=num_heads, key_dim=ff_dim) for _ in range(num_blocks)
        ]
        self.ffn_layers = [
            Dense(ff_dim, activation="relu", kernel_regularizer=l1(l1_lambda)) for _ in range(num_blocks)
        ]
        self.dropouts = [Dropout(dropout_rate) for _ in range(num_blocks)]
        self.layer_norms_self = [LayerNormalization() for _ in range(num_blocks)]
        self.layer_norms_cross = [LayerNormalization() for _ in range(num_blocks)]
        self.layer_norms_ffn = [LayerNormalization() for _ in range(num_blocks)]
        self.project_input = Dense(ff_dim, activation="relu", kernel_regularizer=l1(l1_lambda))
        self.final_dense = Dense(output_dim, kernel_regularizer=l1(l1_lambda))

    def call(self, encoded_inputs, target_inputs):
        x = self.project_input(target_inputs)
        x = tf.expand_dims(x, axis=1)
        for i in range(self.num_blocks):
            attn_output_self = self.attention_layers_self[i](x, x)
            x = self.layer_norms_self[i](x + attn_output_self)
            attn_output_cross = self.attention_layers_cross[i](x, encoded_inputs)
            x = self.layer_norms_cross[i](x + attn_output_cross)
            ffn_output = self.ffn_layers[i](x)
            x = self.layer_norms_ffn[i](x + ffn_output)
        return self.final_dense(tf.squeeze(x, axis=1))

    def get_config(self):
        config = super(Decoder, self).get_config()
        config.update({
            "ff_dim": self.project_input.units,
            "num_heads": len(self.attention_layers_self),
            "num_blocks": self.num_blocks,
            "output_dim": self.final_dense.units
        })
        return config

#CustomBatchGenerator class:
class CustomBatchGenerator(Sequence):
    def __init__(self, X, y, group_ids, batch_size=10, shuffle=True, noise_std=0.05):
        self.X = X
        self.y = y
        self.group_ids = group_ids  # Group column from the DataFrame
        self.unique_group_ids = group_ids.unique()  # Unique group IDs
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.noise_std = noise_std  # Standard deviation of Gaussian noise
        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.unique_group_ids) / self.batch_size))

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.unique_group_ids)

    def __getitem__(self, index):
        # Get batch group IDs
        batch_group_ids = self.unique_group_ids[index * self.batch_size:(index + 1) * self.batch_size]
        group_indices = np.where(self.group_ids.isin(batch_group_ids))[0]

        # Collect batch data
        X_batch = self.X[group_indices]
        y_batch = self.y[group_indices]

        # Add Gaussian noise to the decoder input
        decoder_input = y_batch + np.random.normal(loc=0.0, scale=self.noise_std, size=y_batch.shape)

        return (X_batch, decoder_input), y_batch

# First custom loss function with decoder penalty
def weighted_loss_decoder(y_true, y_pred):
    alpha = 0.7  # Weight for primary loss
    beta = 0.3   # Weight for decoder penalty

    base_loss = tf.keras.losses.MeanAbsoluteError()(y_true, y_pred)
    
    # Penalize the decoder influence
    decoder_reg = tf.reduce_mean(tf.abs(y_true - y_pred))  

    return alpha * base_loss + beta * decoder_reg

# Second custom loss function with separate weights for kp and kt
def weighted_loss_kp_kt(y_true, y_pred): #normalized loss
    kt_true, kp_true = y_true[:, 0], y_true[:, 1]
    kt_pred, kp_pred = y_pred[:, 0], y_pred[:, 1]

    # Calculate losses
    loss_kt = tf.keras.losses.MeanAbsoluteError()(kt_true, kt_pred)
    loss_kp = tf.keras.losses.MeanAbsoluteError()(kp_true, kp_pred)

    # Get standard deviations from a pre-calculated source (e.g., training data)
    std_kt = tf.constant(y_train_scaled[:, 0].std(), dtype=tf.float32)
    std_kp = tf.constant(y_train_scaled[:, 1].std(), dtype=tf.float32)

    # Normalize losses by standard deviation
    normalized_loss_kt = loss_kt / std_kt
    normalized_loss_kp = loss_kp / std_kp

    # Combine with a new set of weights
    return 1.5 * normalized_loss_kt + 1.5 * normalized_loss_kp

# Combined loss function
def combined_loss(y_true, y_pred):
    loss1 = weighted_loss_decoder(y_true, y_pred)
    loss2 = weighted_loss_kp_kt(y_true, y_pred)

    lambda1 = 0.3
    lambda2 = 0.7

    return lambda1 * loss1 + lambda2 * loss2
                    
# Create the encoder-decoder model:
def create_encoder_decoder_model(input_dim, output_dim, num_heads=4, ff_dim=128, num_blocks=4):
    encoder_input = Input(shape=(input_dim,))
    decoder_input = Input(shape=(output_dim,))
    encoder_output = Encoder(ff_dim=ff_dim, num_heads=num_heads, num_blocks=num_blocks)(encoder_input)
    decoder_output = Decoder(ff_dim=ff_dim, num_heads=num_heads, num_blocks=num_blocks, output_dim=output_dim, name="decoder")(encoder_output, decoder_input)
    return Model(inputs=[encoder_input, decoder_input], outputs=decoder_output)

# Model Creation
model = create_encoder_decoder_model(input_dim=7, output_dim=2)
model.compile(optimizer=Adam(learning_rate=0.001), loss=combined_loss)

# Training the model using the custom batch generator
train_generator = CustomBatchGenerator(
    X_train_scaled, 
    y_train_scaled, 
    train_data_final['group_id'], 
    batch_size=10
)

train_batch = train_generator[0]
print(f"X_batch shape: {train_batch[0][0].shape}")
print(f"y_batch shape: {train_batch[1].shape}")

val_generator = CustomBatchGenerator(
    X_val_scaled, 
    y_val_scaled, 
    val_data['group_id'], 
    batch_size=10
)

# Training the model using the custom batch generator
early_stopping = EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',       
    factor=0.1,               
    patience=5,               
    verbose=1,                
    min_lr=1e-7               
)
history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=100,
    callbacks=[early_stopping, reduce_lr]
)

# Save Model
model_save_path = os.path.join(current_directory, "TNN2_a40_kt_kp_predictor.keras")
model.save(model_save_path)
model.summary()
