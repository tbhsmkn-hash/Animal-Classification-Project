"""
Grad-CAM Visualization untuk model klasifikasi
"""
import numpy as np
import cv2
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
from PIL import Image

def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
    """
    Generate Grad-CAM heatmap
    
    Parameters:
    -----------
    img_array : np.ndarray
        Preprocessed image array (1, H, W, C)
    model : keras.Model
        Trained model
    last_conv_layer_name : str
        Name of last convolutional layer
    pred_index : int, optional
        Class index to visualize
    
    Returns:
    --------
    np.ndarray : Heatmap array
    """
    # Create model that maps input image to activations and predictions
    grad_model = keras.models.Model(
        [model.inputs], 
        [model.get_layer(last_conv_layer_name).output, model.output]
    )
    
    # Compute gradient
    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]
    
    # Gradient of the class with respect to feature map
    grads = tape.gradient(class_channel, last_conv_layer_output)
    
    # Global average pooling of gradients
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    # Weight the feature maps
    last_conv_layer_output = last_conv_layer_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    
    # Normalize heatmap
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy()

def display_gradcam(img, heatmap, alpha=0.4):
    """
    Superimpose heatmap on original image
    
    Parameters:
    -----------
    img : PIL.Image or np.ndarray
        Original image
    heatmap : np.ndarray
        Grad-CAM heatmap
    alpha : float
        Transparency factor
    
    Returns:
    --------
    np.ndarray : Superimposed image
    """
    # Convert PIL to numpy if needed
    if isinstance(img, Image.Image):
        img = np.array(img)
    
    # Resize heatmap to match image
    heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    
    # Convert heatmap to RGB
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    
    # Superimpose
    superimposed = cv2.addWeighted(heatmap, alpha, img, 1 - alpha, 0)
    
    return superimposed

def find_last_conv_layer(model):
    """Find last convolutional layer in model"""
    for layer in reversed(model.layers):
        if isinstance(layer, keras.layers.Conv2D):
            return layer.name
    return None