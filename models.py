"""
=============================================================================
MODEL ARCHITECTURES
=============================================================================
Author: [Your Name]
Date: [Date]
Description: Contains proposed EnHCT-Net and baseline models
=============================================================================
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.applications import ResNet50, VGG16, EfficientNetB0


# ============================================
# CUSTOM LAYERS FOR TRANSFORMER
# ============================================

class MultiHeadAttention(layers.Layer):
    """
    Multi-Head Self-Attention Layer
    
    This is the key component of Transformer architecture
    that allows the model to focus on different parts of the input
    """
    
    def __init__(self, embed_dim, num_heads, **kwargs):
        super(MultiHeadAttention, self).__init__(**kwargs)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        # Dense layers for Query, Key, Value
        self.query = layers.Dense(embed_dim)
        self.key = layers.Dense(embed_dim)
        self.value = layers.Dense(embed_dim)
        self.output_dense = layers.Dense(embed_dim)
    
    def call(self, inputs):
        batch_size = tf.shape(inputs)[0]
        
        # Generate Q, K, V
        q = self.query(inputs)
        k = self.key(inputs)
        v = self.value(inputs)
        
        # Reshape for multi-head
        q = tf.reshape(q, (batch_size, -1, self.num_heads, self.head_dim))
        k = tf.reshape(k, (batch_size, -1, self.num_heads, self.head_dim))
        v = tf.reshape(v, (batch_size, -1, self.num_heads, self.head_dim))
        
        # Transpose for attention calculation
        q = tf.transpose(q, [0, 2, 1, 3])
        k = tf.transpose(k, [0, 2, 1, 3])
        v = tf.transpose(v, [0, 2, 1, 3])
        
        # Scaled dot-product attention
        scale = tf.math.sqrt(tf.cast(self.head_dim, tf.float32))
        attention_scores = tf.matmul(q, k, transpose_b=True) / scale
        attention_weights = tf.nn.softmax(attention_scores, axis=-1)
        
        # Apply attention to values
        attention_output = tf.matmul(attention_weights, v)
        
        # Reshape back
        attention_output = tf.transpose(attention_output, [0, 2, 1, 3])
        attention_output = tf.reshape(attention_output, (batch_size, -1, self.embed_dim))
        
        return self.output_dense(attention_output)
    
    def get_config(self):
        config = super().get_config()
        config.update({
            "embed_dim": self.embed_dim,
            "num_heads": self.num_heads
        })
        return config


class TransformerBlock(layers.Layer):
    """
    Transformer Encoder Block
    
    Consists of:
    1. Multi-Head Self-Attention
    2. Feed-Forward Network
    3. Layer Normalization
    4. Residual Connections
    """
    
    def __init__(self, embed_dim, num_heads, ff_dim, dropout_rate=0.1, **kwargs):
        super(TransformerBlock, self).__init__(**kwargs)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.dropout_rate = dropout_rate
        
        # Attention layer
        self.attention = MultiHeadAttention(embed_dim, num_heads)
        
        # Feed-forward network
        self.ffn = keras.Sequential([
            layers.Dense(ff_dim, activation='gelu'),
            layers.Dense(embed_dim)
        ])
        
        # Layer normalization
        self.norm1 = layers.LayerNormalization(epsilon=1e-6)
        self.norm2 = layers.LayerNormalization(epsilon=1e-6)
        
        # Dropout
        self.dropout1 = layers.Dropout(dropout_rate)
        self.dropout2 = layers.Dropout(dropout_rate)
    
    def call(self, inputs, training=False):
        # Attention with residual connection
        attn_output = self.attention(inputs)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.norm1(inputs + attn_output)
        
        # FFN with residual connection
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        out2 = self.norm2(out1 + ffn_output)
        
        return out2
    
    def get_config(self):
        config = super().get_config()
        config.update({
            "embed_dim": self.embed_dim,
            "num_heads": self.num_heads,
            "ff_dim": self.ff_dim,
            "dropout_rate": self.dropout_rate
        })
        return config


# ============================================
# PROPOSED MODEL: EnHCT-Net
# ============================================

def build_enhct_net(input_shape, num_classes, embed_dim=256, num_heads=8, 
                    num_transformer_layers=2, dropout_rate=0.3):
    """
    Build Enhanced Hybrid CNN-Transformer Network (EnHCT-Net)
    
    Architecture:
    1. CNN Backbone (ResNet50) - Feature Extraction
    2. Multi-Scale Feature Fusion
    3. Transformer Encoder - Global Attention
    4. Classification Head
    
    Parameters:
    -----------
    input_shape : tuple
        Shape of input images (H, W, C)
    num_classes : int
        Number of output classes
    embed_dim : int
        Embedding dimension for transformer
    num_heads : int
        Number of attention heads
    num_transformer_layers : int
        Number of transformer blocks
    dropout_rate : float
        Dropout rate
        
    Returns:
    --------
    keras.Model : Complete EnHCT-Net model
    """
    
    # Input layer
    inputs = layers.Input(shape=input_shape)
    
    # ===== STAGE 1: CNN BACKBONE =====
    # Use pre-trained ResNet50 for feature extraction
    backbone = ResNet50(
        weights='imagenet',
        include_top=False,
        input_shape=input_shape
    )
    
    # Freeze early layers (train only last 20 layers)
    for layer in backbone.layers[:-20]:
        layer.trainable = False
    
    # Extract features
    cnn_features = backbone(inputs)
    
    # ===== STAGE 2: MULTI-SCALE FEATURE FUSION =====
    # Path 1: Global Average Pooling
    gap = layers.GlobalAveragePooling2D()(cnn_features)
    gap = layers.Dense(embed_dim)(gap)
    gap = layers.Reshape((1, embed_dim))(gap)
    
    # Path 2: Global Max Pooling
    gmp = layers.GlobalMaxPooling2D()(cnn_features)
    gmp = layers.Dense(embed_dim)(gmp)
    gmp = layers.Reshape((1, embed_dim))(gmp)
    
    # Path 3: Spatial Features
    spatial = layers.Reshape((-1, cnn_features.shape[-1]))(cnn_features)
    spatial = layers.Dense(embed_dim)(spatial)
    
    # Concatenate all paths
    fused = layers.Concatenate(axis=1)([gap, gmp, spatial])
    
    # ===== STAGE 3: POSITIONAL ENCODING =====
    seq_length = tf.shape(fused)[1]
    positions = tf.range(start=0, limit=seq_length, delta=1)
    pos_embedding = layers.Embedding(input_dim=1000, output_dim=embed_dim)(positions)
    fused = fused + pos_embedding
    
    # ===== STAGE 4: TRANSFORMER ENCODER =====
    x = fused
    for i in range(num_transformer_layers):
        x = TransformerBlock(
            embed_dim=embed_dim,
            num_heads=num_heads,
            ff_dim=embed_dim * 4,
            dropout_rate=dropout_rate,
            name=f'transformer_block_{i}'
        )(x)
    
    # ===== STAGE 5: CLASSIFICATION HEAD =====
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    # Create model
    model = models.Model(inputs=inputs, outputs=outputs, name='EnHCT_Net')
    
    return model


# ============================================
# BASELINE MODELS
# ============================================

def build_simple_cnn(input_shape, num_classes):
    """
    Simple CNN Baseline Model
    
    A basic CNN architecture for comparison
    """
    model = models.Sequential([
        # Block 1
        layers.Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=input_shape),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Block 2
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Block 3
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Classification head
        layers.GlobalAveragePooling2D(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ], name='Simple_CNN')
    
    return model


def build_resnet50_baseline(input_shape, num_classes):
    """
    ResNet50 Baseline with Transfer Learning
    """
    # Load pre-trained ResNet50
    base_model = ResNet50(
        weights='imagenet',
        include_top=False,
        input_shape=input_shape
    )
    
    # Freeze all layers
    for layer in base_model.layers:
        layer.trainable = False
    
    # Add classification head
    x = base_model.output
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    model = models.Model(inputs=base_model.input, outputs=outputs, name='ResNet50_Baseline')
    
    return model


def build_vgg16_baseline(input_shape, num_classes):
    """
    VGG16 Baseline with Transfer Learning
    """
    base_model = VGG16(
        weights='imagenet',
        include_top=False,
        input_shape=input_shape
    )
    
    for layer in base_model.layers:
        layer.trainable = False
    
    x = base_model.output
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    model = models.Model(inputs=base_model.input, outputs=outputs, name='VGG16_Baseline')
    
    return model


def build_efficientnet_baseline(input_shape, num_classes):
    """
    EfficientNetB0 Baseline with Transfer Learning
    """
    base_model = EfficientNetB0(
        weights='imagenet',
        include_top=False,
        input_shape=input_shape
    )
    
    for layer in base_model.layers:
        layer.trainable = False
    
    x = base_model.output
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    model = models.Model(inputs=base_model.input, outputs=outputs, name='EfficientNet_Baseline')
    
    return model


# ============================================
# MODEL COMPILATION
# ============================================

def compile_model(model, learning_rate=1e-4):
    """
    Compile model with optimizer and loss
    """
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy',
                keras.metrics.Precision(name='precision'),
                keras.metrics.Recall(name='recall')]
    )
    
    return model


# ============================================
# USAGE EXAMPLE
# ============================================

if __name__ == "__main__":
    # Configuration
    input_shape = (224, 224, 3)
    num_classes = 10
    
    # Build proposed model
    print("Building EnHCT-Net (Proposed Model)...")
    enhct_model = build_enhct_net(input_shape, num_classes)
    enhct_model = compile_model(enhct_model)
    enhct_model.summary()
    
    print("\n" + "="*50)
    
    # Build baseline models
    print("\nBuilding Baseline Models...")
    
    simple_cnn = build_simple_cnn(input_shape, num_classes)
    simple_cnn = compile_model(simple_cnn)
    print(f"Simple CNN: {simple_cnn.count_params():,} parameters")
    
    resnet_baseline = build_resnet50_baseline(input_shape, num_classes)
    resnet_baseline = compile_model(resnet_baseline)
    print(f"ResNet50 Baseline: {resnet_baseline.count_params():,} parameters")
    
    print("\n✓ All models built successfully!")