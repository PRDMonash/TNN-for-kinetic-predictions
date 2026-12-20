#This code tests the TNN1 for predicting reaction profiles on a group of tests
#The test csv files must contain three columns: timesteps, kp (copied over all rows), kt (copied over all rows)
import joblib
import numpy as np
import pandas as pd
import os
import glob
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import Dense, Dropout, MultiHeadAttention, LayerNormalization, Input, Layer
from tensorflow.keras.regularizers import l1, l2
import re
from sklearn.metrics import r2_score

def sci_notation(val, precision=2):
    s = f"{val:.{precision}e}"
    base, exp = s.split("e")
    exp = int(exp)
    return f"${base} × 10^{{{exp}}}$"

#Reload Encoder Layer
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

#Reload Decoder Layer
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

# First custom loss function with decoder penalty
def weighted_loss_decoder(y_true, y_pred):
    alpha = 0.7  # Weight for primary loss
    beta = 0.3  # Weight for decoder penalty

    base_loss = tf.keras.losses.MeanAbsoluteError()(y_true, y_pred)
    
    # Penalize the decoder influence
    decoder_reg = tf.reduce_mean(tf.abs(y_true - y_pred))  

    return alpha * base_loss + beta * decoder_reg

# Second custom loss function with separate weights for kp and kt
def weighted_loss_conv_Mn(y_true, y_pred):
    weight_conv = 1.5  # Adjust as needed
    weight_Mn = 1.5 # Adjust as needed

    conv_true, Mn_true = y_true[:, 0], y_true[:, 1]
    conv_pred, Mn_pred = y_pred[:, 0], y_pred[:, 1]

    loss_conv = tf.keras.losses.MeanAbsoluteError()(conv_true, conv_pred)
    loss_Mn = tf.keras.losses.MeanAbsoluteError()(Mn_true, Mn_pred)

    return weight_conv * loss_conv + weight_Mn * loss_Mn

# Combined loss function
def combined_loss(y_true, y_pred):
    loss1 = weighted_loss_decoder(y_true, y_pred)
    loss2 = weighted_loss_conv_Mn(y_true, y_pred)

    lambda1 = 0.3
    lambda2 = 0.7

    return lambda1 * loss1 + lambda2 * loss2

# Load model and scalers
model_path = r"G:\My Drive\Project1-PREDICI\FRP\LLM1\TestLLM1\TNN1_A40.keras"
scaler_dir = r"G:\My Drive\Project1-PREDICI\FRP\LLM1\TestLLM1"
model = tf.keras.models.load_model(model_path, custom_objects={"Encoder": Encoder, "Decoder": Decoder, "combined_loss": combined_loss})
print("Model loaded.")

scaler_t = joblib.load(os.path.join(scaler_dir, "TNN1_scaler_t.pkl"))
scaler_conv = joblib.load(os.path.join(scaler_dir, "TNN1_scaler_conv.pkl"))
scaler_Mn = joblib.load(os.path.join(scaler_dir, "TNN1_scaler_Mn.pkl"))
scaler_kt = joblib.load(os.path.join(scaler_dir, "TNN1_scaler_kt.pkl"))
scaler_kp = joblib.load(os.path.join(scaler_dir, "TNN1_scaler_kp.pkl"))
print("Scalers loaded.")

# Directory containing test files
test_dir = r"G:\My Drive\Project1-PREDICI\FRP\LLM1\TestLLM1"
test_files = [f for f in os.listdir(test_dir) if re.match(r"test\d+LLm1\.csv", f, re.IGNORECASE)]

# Process each file
for file_name in sorted(test_files):
    input_csv_path = os.path.join(test_dir, file_name)
    print(f"\nProcessing file: {file_name}")
    input_data = pd.read_csv(input_csv_path)
    input_data = input_data[(input_data != 0).all(axis=1)]

    X_input = input_data[['Timestep', 'kt', 'kp']].copy()
    t_scaled = scaler_t.transform(X_input[['Timestep']])
    kt_scaled = scaler_kt.transform(X_input[['kt']])
    kp_scaled = scaler_kp.transform(X_input[['kp']])
    X_scaled = np.hstack([t_scaled, kt_scaled, kp_scaled])

    # Create the decoder input
    decoder_input = np.zeros((X_scaled.shape[0], 2))  # Initialize

    # Predict using the model
    y_pred_scaled = model.predict([X_scaled, decoder_input])

    conv_pred = scaler_conv.inverse_transform(y_pred_scaled[:, [0]])
    Mn_pred = scaler_Mn.inverse_transform(y_pred_scaled[:, [1]])

    # Add predictions to the DataFrame
    input_data['Predicted_Conversion'] = conv_pred
    input_data['Predicted_Mn'] = Mn_pred

    # Extract true conversion and Mn values from the CSV
    true_conv = input_data["Conversion"].values
    true_Mn = input_data["Mn"].values
    X_np = X_input.to_numpy()

    # Plot Conversion vs Time
    plt.figure()
    plt.plot(X_input["Timestep"], true_conv, label="Actual Conversion", linestyle="dashed", color="blue")
    plt.plot(input_data['Timestep'], conv_pred, label='Predicted Conversion', linestyle="solid", color="red")
    r2_conv = r2_score(true_conv, conv_pred)
    plt.plot([], [], ' ', label=f'R² = {r2_conv:.3f}')
    plt.xlabel(r'$t$ / s', fontsize=16)
    plt.ylabel('conversion', fontsize=16)
    plt.title(
    fr'$k_t$ = {sci_notation(X_np[0, 1])} and $k_p$ = {sci_notation(X_np[0, 2])}')
    plt.grid(True)
    plt.legend(fontsize=14)
    plt.xticks(fontsize=13)
    plt.yticks(fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(test_dir, f"v48ConvvsTime{file_name}test.png"))
    plt.close()
   
    # Plot Mn vs Time
    plt.figure()
    plt.plot(X_input["Timestep"], true_Mn, label="Actual $M_n$", linestyle="dashed", color="blue")
    plt.plot(input_data['Timestep'], Mn_pred, label='Predicted $M_n$', linestyle="solid", color="red")
    r2_Mn = r2_score(true_Mn, Mn_pred)
    plt.plot([], [], ' ', label=f'R² = {r2_Mn:.3f}')
    plt.xlabel(r'$t$ / s', fontsize=16)
    plt.ylabel(r'$M_n$ / g$\cdot$mol$^{-1}$', fontsize=16)
    plt.title(
    fr'$k_t$ = {sci_notation(X_np[0, 1])} and $k_p$ = {sci_notation(X_np[0, 2])}')
    plt.grid(True)
    plt.legend(fontsize=14)
    plt.xticks(fontsize=13)
    plt.yticks(fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(test_dir, f"v48MnvsTime{file_name}test.png"))
    plt.close()
    
print("\n All predictions and plots saved.")
