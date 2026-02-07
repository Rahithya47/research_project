"""
=============================================================================
DATA PREPROCESSING MODULE
=============================================================================
Author: [Your Name]
Date: [Date]
Description: Handles data loading, preprocessing, and augmentation
=============================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split

# Set random seed for reproducibility
np.random.seed(42)
tf.random.set_seed(42)


class DataPreprocessor:
    """
    Class to handle all data preprocessing operations
    """
    
    def __init__(self, image_size=(224, 224), batch_size=32, num_classes=10):
        """
        Initialize preprocessor with configuration
        
        Parameters:
        -----------
        image_size : tuple
            Target size for images (height, width)
        batch_size : int
            Batch size for training
        num_classes : int
            Number of classification classes
        """
        self.image_size = image_size
        self.batch_size = batch_size
        self.num_classes = num_classes
        self.class_names = None
        
    def load_cifar10(self):
        """
        Load CIFAR-10 dataset
        
        Returns:
        --------
        tuple: (x_train, y_train), (x_test, y_test)
        """
        print("Loading CIFAR-10 dataset...")
        
        # Load data
        (x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()
        
        # Class names for CIFAR-10
        self.class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                           'dog', 'frog', 'horse', 'ship', 'truck']
        
        print(f"Training samples: {len(x_train)}")
        print(f"Testing samples: {len(x_test)}")
        print(f"Image shape: {x_train[0].shape}")
        print(f"Classes: {self.class_names}")
        
        return (x_train, y_train), (x_test, y_test)
    
    def load_cifar100(self):
        """
        Load CIFAR-100 dataset
        """
        print("Loading CIFAR-100 dataset...")
        (x_train, y_train), (x_test, y_test) = keras.datasets.cifar100.load_data()
        self.num_classes = 100
        
        print(f"Training samples: {len(x_train)}")
        print(f"Testing samples: {len(x_test)}")
        
        return (x_train, y_train), (x_test, y_test)
    
    def load_mnist(self):
        """
        Load MNIST dataset (converted to RGB)
        """
        print("Loading MNIST dataset...")
        (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
        
        # Convert grayscale to RGB (3 channels)
        x_train = np.stack([x_train] * 3, axis=-1)
        x_test = np.stack([x_test] * 3, axis=-1)
        
        self.class_names = [str(i) for i in range(10)]
        
        print(f"Training samples: {len(x_train)}")
        print(f"Testing samples: {len(x_test)}")
        
        return (x_train, y_train), (x_test, y_test)
    
    def preprocess_data(self, x_train, y_train, x_test, y_test):
        """
        Preprocess the data: resize, normalize, encode labels
        
        Parameters:
        -----------
        x_train, y_train, x_test, y_test : numpy arrays
            Raw data
            
        Returns:
        --------
        tuple: Preprocessed data
        """
        print("\n--- Preprocessing Data ---")
        
        # Step 1: Resize images
        print(f"Step 1: Resizing images to {self.image_size}...")
        # Resize in chunks to avoid OOM on systems with limited RAM
        def _resize_in_chunks(arr, size, chunk=50):
            resized_parts = []
            for i in range(0, len(arr), chunk):
                resized_parts.append(tf.image.resize(arr[i:i+chunk], size).numpy())
            return np.concatenate(resized_parts, axis=0)

        x_train_resized = _resize_in_chunks(x_train, self.image_size, chunk=50)
        x_test_resized = _resize_in_chunks(x_test, self.image_size, chunk=50)
        
        # Step 2: Normalize to [0, 1]
        print("Step 2: Normalizing pixel values to [0, 1]...")
        x_train_norm = x_train_resized.astype('float32') / 255.0
        x_test_norm = x_test_resized.astype('float32') / 255.0
        
        # Step 3: Standardize (zero mean, unit variance)
        print("Step 3: Standardizing data (mean=0, std=1)...")
        mean = np.mean(x_train_norm, axis=(0, 1, 2))
        std = np.std(x_train_norm, axis=(0, 1, 2))
        
        x_train_std = (x_train_norm - mean) / (std + 1e-7)
        x_test_std = (x_test_norm - mean) / (std + 1e-7)
        
        # Step 4: Flatten labels
        y_train_flat = y_train.flatten()
        y_test_flat = y_test.flatten()
        
        # Step 5: One-hot encode labels
        print("Step 4: One-hot encoding labels...")
        y_train_onehot = keras.utils.to_categorical(y_train_flat, self.num_classes)
        y_test_onehot = keras.utils.to_categorical(y_test_flat, self.num_classes)
        
        print(f"\nFinal shapes:")
        print(f"  x_train: {x_train_std.shape}")
        print(f"  y_train: {y_train_onehot.shape}")
        print(f"  x_test: {x_test_std.shape}")
        print(f"  y_test: {y_test_onehot.shape}")
        
        return x_train_std, y_train_onehot, x_test_std, y_test_onehot, y_train_flat, y_test_flat
    
    def split_train_val(self, x_train, y_train, val_size=0.1):
        """
        Split training data into train and validation sets
        
        Parameters:
        -----------
        x_train, y_train : numpy arrays
            Training data
        val_size : float
            Proportion for validation (default 10%)
            
        Returns:
        --------
        tuple: x_train, x_val, y_train, y_val
        """
        print(f"\nSplitting data: {int((1-val_size)*100)}% train, {int(val_size*100)}% validation...")
        
        x_train, x_val, y_train, y_val = train_test_split(
            x_train, y_train,
            test_size=val_size,
            random_state=42,
            stratify=np.argmax(y_train, axis=1)
        )
        
        print(f"Training samples: {len(x_train)}")
        print(f"Validation samples: {len(x_val)}")
        
        return x_train, x_val, y_train, y_val
    
    def create_augmentation_generator(self):
        """
        Create data augmentation generator for training
        
        Returns:
        --------
        ImageDataGenerator: Configured augmentation generator
        """
        train_datagen = ImageDataGenerator(
            rotation_range=15,          # Rotate up to 15 degrees
            width_shift_range=0.1,      # Shift horizontally
            height_shift_range=0.1,     # Shift vertically
            horizontal_flip=True,       # Random horizontal flip
            zoom_range=0.1,             # Random zoom
            shear_range=0.1,            # Shear transformation
            fill_mode='nearest'         # Fill mode for new pixels
        )
        
        return train_datagen
    
    def visualize_samples(self, x_data, y_data, num_samples=16, save_path=None):
        """
        Visualize sample images from dataset
        
        Parameters:
        -----------
        x_data : numpy array
            Image data
        y_data : numpy array
            Labels (one-hot encoded)
        num_samples : int
            Number of samples to display
        save_path : str
            Path to save the figure
        """
        plt.figure(figsize=(12, 12))
        
        # Random indices
        indices = np.random.choice(len(x_data), num_samples, replace=False)
        
        for i, idx in enumerate(indices):
            plt.subplot(4, 4, i + 1)
            
            # Denormalize for display
            img = x_data[idx]
            img = (img - img.min()) / (img.max() - img.min())
            
            plt.imshow(img)
            
            # Get label
            label_idx = np.argmax(y_data[idx])
            if self.class_names:
                label = self.class_names[label_idx]
            else:
                label = str(label_idx)
            
            plt.title(label, fontsize=10)
            plt.axis('off')
        
        plt.suptitle('Sample Images from Dataset', fontsize=14)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Figure saved to {save_path}")
        
        plt.show()
    
    def visualize_augmentation(self, x_data, y_data, save_path=None):
        """
        Visualize data augmentation effects
        """
        datagen = self.create_augmentation_generator()
        
        # Take one sample image
        sample_img = x_data[0:1]
        sample_label = y_data[0]
        
        plt.figure(figsize=(12, 8))
        
        # Original
        plt.subplot(3, 4, 1)
        img = (sample_img[0] - sample_img[0].min()) / (sample_img[0].max() - sample_img[0].min())
        plt.imshow(img)
        plt.title('Original')
        plt.axis('off')
        
        # Augmented versions
        i = 2
        for batch in datagen.flow(sample_img, batch_size=1):
            plt.subplot(3, 4, i)
            img = (batch[0] - batch[0].min()) / (batch[0].max() - batch[0].min())
            plt.imshow(img)
            plt.title(f'Augmented {i-1}')
            plt.axis('off')
            i += 1
            if i > 12:
                break
        
        plt.suptitle('Data Augmentation Examples', fontsize=14)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()


# ============================================
# USAGE EXAMPLE - Run this to test
# ============================================
if __name__ == "__main__":
    # Initialize preprocessor
    preprocessor = DataPreprocessor(
        image_size=(224, 224),
        batch_size=32,
        num_classes=10
    )
    
    # Load CIFAR-10 dataset
    (x_train, y_train), (x_test, y_test) = preprocessor.load_cifar10()
    
    # Preprocess data
    x_train, y_train_oh, x_test, y_test_oh, y_train_labels, y_test_labels = \
        preprocessor.preprocess_data(x_train, y_train, x_test, y_test)
    
    # Split into train and validation
    x_train, x_val, y_train_oh, y_val_oh = preprocessor.split_train_val(x_train, y_train_oh)
    
    # Visualize samples
    preprocessor.visualize_samples(x_train, y_train_oh, save_path='results/sample_images.png')
    
    # Visualize augmentation
    preprocessor.visualize_augmentation(x_train, y_train_oh, save_path='results/augmentation.png')
    
    print("\n✓ Data preprocessing completed successfully!")