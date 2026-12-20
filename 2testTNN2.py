#This code imports the saved model (TNN2, for predicting rate coefficients) and tests it on a group of tests.
#The test CSVs must contain three columns: timesteps, conversion and Mn.
import os
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import Dense, Dropout, MultiHeadAttention, LayerNormalization, Input, Layer
from tensorflow.keras.losses import MeanAbsoluteError, MeanSquaredError
from tensorflow.keras.regularizers import l1, l2
from tensorflow.keras.layers import MultiHeadAttention, EinsumDense
from tensorflow.keras.layers import Lambda
import keras
from scipy.stats import linregress
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score
import warnings
import re

TF_ENABLE_ONEDNN_OPTS=0

#Reload Encoder Block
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

#Reload Decoder Block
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

                                        
# Get the directory of the current script
current_directory = os.path.dirname(os.path.abspath(__file__))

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
# Enable unsafe deserialization globally
keras.config.enable_unsafe_deserialization()
# Load the trained model
model = tf.keras.models.load_model(os.path.join(current_directory,"v154llm2_a40_kt_kp_predictor.keras"), custom_objects={"Encoder": Encoder, "Decoder": Decoder, "combined_loss": combined_loss})

# Load the saved scalers
scaler_t = joblib.load(os.path.join(current_directory, 'TNN2_scaler_t.pkl'))
scaler_conv = joblib.load(os.path.join(current_directory, 'TNN2_scaler_conv.pkl'))
scaler_Mn = joblib.load(os.path.join(current_directory, 'TNN2_scaler_Mn.pkl'))
scaler_kt = joblib.load(os.path.join(current_directory, 'TNN2_scaler_kt.pkl'))
scaler_kp = joblib.load(os.path.join(current_directory, 'TNN2_scaler_kp.pkl'))
scaler_conv_per_timestep = joblib.load(os.path.join(current_directory, 'TNN2_scaler_conv_per_timestep.pkl'))
scaler_Mn_per_timestep = joblib.load(os.path.join(current_directory, 'TNN2_scaler_Mn_per_timestep.pkl'))
scaler_conv_Mn_interaction = joblib.load(os.path.join(current_directory, 'TNN2_scaler_conv_Mn_interaction.pkl'))
scaler_Mn_per_conv = joblib.load(os.path.join(current_directory, 'TNN2_scaler_Mn_per_conv.pkl'))

all_results = []
test_files = [
    f for f in os.listdir(current_directory)
    if (
        re.match(r"Test_(\d+)\.csv", f, re.IGNORECASE)
        and (1 <= int(re.search(r"Test_(\d+)\.csv", f, re.IGNORECASE).group(1)) <= 400)
    )
]

for file_name in sorted(test_files):
    test_number = int(re.match(r"Test_(\d+)\.csv", file_name, re.IGNORECASE).group(1))
    input_csv_path = os.path.join(current_directory, file_name)
    input_data = pd.read_csv(input_csv_path)

    # Automatically generate required features
    input_data['conv_per_timestep'] = input_data['Conversion'] / input_data['Timestep'].replace(0, np.nan)
    input_data['Mn_per_timestep'] = input_data['Mn'] / input_data['Timestep'].replace(0, np.nan)
    input_data['conv_Mn_interaction'] = input_data['Conversion'] * input_data['Mn']
    input_data['Mn_per_conv'] = input_data['Mn'] / (input_data['Conversion'] + 1e-10)
    #input_data['ln'] = -np.log(1 - np.clip(input_data['Conversion'], None, 1 - 1e-10))
    input_data['neg_ln'] = -np.log(1 - np.clip(input_data['Conversion'], None, 1 - 1e-10))

    # Handle infinities or NaNs after log/divisions
    input_data.replace([np.inf, -np.inf], np.nan, inplace=True)
    input_data.fillna(0, inplace=True)
    input_data = input_data[(input_data != 0).all(axis=1)]

    X_new = input_data[['Timestep', 'Conversion', 'Mn', 'conv_per_timestep', 'Mn_per_timestep', 'conv_Mn_interaction', 'Mn_per_conv']].values
    X_new_scaled = np.zeros_like(X_new)
    X_new_scaled[:, 0] = scaler_t.transform(X_new[:, 0].reshape(-1, 1)).flatten()
    X_new_scaled[:, 1] = scaler_conv.transform(X_new[:, 1].reshape(-1, 1)).flatten()
    X_new_scaled[:, 2] = scaler_Mn.transform(X_new[:, 2].reshape(-1, 1)).flatten()
    X_new_scaled[:, 3] = scaler_conv_per_timestep.transform(X_new[:, 3].reshape(-1, 1)).flatten()
    X_new_scaled[:, 4] = scaler_Mn_per_timestep.transform(X_new[:, 4].reshape(-1, 1)).flatten()
    X_new_scaled[:, 5] = scaler_conv_Mn_interaction.transform(X_new[:, 5].reshape(-1, 1)).flatten()
    X_new_scaled[:, 6] = scaler_Mn_per_conv.transform(X_new[:, 6].reshape(-1, 1)).flatten()

    # Dummy decoder input (can be zeros or based on known values)
    decoder_input = np.zeros((X_new_scaled.shape[0], 2))
    
    # Predict
    y_pred_scaled = model.predict([X_new_scaled, decoder_input], verbose=0)

    # Inverse transform
    y_pred = np.zeros_like(y_pred_scaled)
    y_pred[:, 0] = scaler_kt.inverse_transform(y_pred_scaled[:, 0].reshape(-1, 1)).flatten()
    y_pred[:, 1] = scaler_kp.inverse_transform(y_pred_scaled[:, 1].reshape(-1, 1)).flatten()

    # Compute the average of the entire column
    Predicted_kt = np.mean(y_pred[:, 0])  # Average of all kt predictions
    Predicted_kp = np.mean(y_pred[:, 1])  # Average of all kp predictions

    if "kt" in input_data.columns and "kp" in input_data.columns:
        avg_actual_kt = np.mean(input_data["kt"].values)
        avg_actual_kp = np.mean(input_data["kp"].values)
        k = np.mean(input_data["Slope"].values)
        R2 = np.mean(input_data["R2"].values)

    all_results.append([test_number, avg_actual_kt, avg_actual_kp, k, Predicted_kp, Predicted_kt, R2])

# Save to Excel
df_results = pd.DataFrame(
    all_results,
    columns=["Test Number", "Actual kt", "Actual kp", "k - slope", "Predicted kp", "Predicted kt", "R2"]
)
output_excel_path = os.path.join(current_directory, "TNN2_tests.xlsx")
df_results.to_excel(output_excel_path, index=False)

print(f" Results saved to {output_excel_path}")
