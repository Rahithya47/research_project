"""
=============================================================================
TRAINING AND EVALUATION MODULE
=============================================================================
Author: [Your Name]
Date: [Date]
Description: Handles model training, evaluation, and metrics calculation
=============================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import callbacks

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    auc
)
from sklearn.preprocessing import label_binarize


class ModelTrainer:
    """
    Handles model training with callbacks
    """
    
    def __init__(self, epochs=50, batch_size=32, patience=10):
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.history = None
    
    def get_callbacks(self, model_name, model_path='./models/'):
        """
        Create training callbacks
        """
        callback_list = [
            # Early stopping - stops training when validation loss stops improving
            callbacks.EarlyStopping(
                monitor='val_loss',
                patience=self.patience,
                restore_best_weights=True,
                verbose=1
            ),
            
            # Reduce learning rate when loss plateaus
            callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            ),
            
            # Save best model
            callbacks.ModelCheckpoint(
                filepath=f'{model_path}{model_name}_best.h5',
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            )
        ]
        
        return callback_list
    
    def train(self, model, x_train, y_train, x_val, y_val, model_name='model'):
        """
        Train the model
        
        Parameters:
        -----------
        model : keras.Model
            Model to train
        x_train, y_train : numpy arrays
            Training data
        x_val, y_val : numpy arrays
            Validation data
        model_name : str
            Name for saving
            
        Returns:
        --------
        History : Training history
        """
        print("\n" + "="*60)
        print(f"TRAINING: {model_name}")
        print("="*60)
        
        callback_list = self.get_callbacks(model_name)
        
        self.history = model.fit(
            x_train, y_train,
            batch_size=self.batch_size,
            epochs=self.epochs,
            validation_data=(x_val, y_val),
            callbacks=callback_list,
            verbose=1
        )
        
        return self.history


class ModelEvaluator:
    """
    Handles model evaluation and metrics calculation
    """
    
    def __init__(self, class_names=None):
        self.class_names = class_names
    
    def evaluate(self, model, x_test, y_test_onehot, y_test_labels):
        """
        Comprehensive model evaluation
        
        Parameters:
        -----------
        model : keras.Model
            Trained model
        x_test : numpy array
            Test images
        y_test_onehot : numpy array
            One-hot encoded labels
        y_test_labels : numpy array
            Integer labels
            
        Returns:
        --------
        dict : All metrics
        """
        print("\n" + "="*60)
        print("MODEL EVALUATION")
        print("="*60)
        
        # Get predictions
        y_pred_proba = model.predict(x_test, verbose=0)
        y_pred = np.argmax(y_pred_proba, axis=1)
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y_test_labels, y_pred),
            'precision_macro': precision_score(y_test_labels, y_pred, average='macro'),
            'precision_weighted': precision_score(y_test_labels, y_pred, average='weighted'),
            'recall_macro': recall_score(y_test_labels, y_pred, average='macro'),
            'recall_weighted': recall_score(y_test_labels, y_pred, average='weighted'),
            'f1_macro': f1_score(y_test_labels, y_pred, average='macro'),
            'f1_weighted': f1_score(y_test_labels, y_pred, average='weighted')
        }
        
        # Print metrics
        print("\nMetrics Summary:")
        print("-" * 40)
        for metric, value in metrics.items():
            print(f"  {metric}: {value:.4f}")
        
        # Detailed classification report
        print("\nClassification Report:")
        print("-" * 40)
        target_names = self.class_names if self.class_names else None
        print(classification_report(y_test_labels, y_pred, target_names=target_names))
        
        return metrics, y_pred, y_pred_proba


class ResultVisualizer:
    """
    Visualization of training results and evaluation metrics
    """
    
    def __init__(self, save_path='./results/'):
        self.save_path = save_path
        plt.style.use('seaborn-v0_8-whitegrid')
    
    def plot_training_curves(self, history, model_name):
        """
        Plot accuracy and loss curves
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Accuracy
        axes[0].plot(history.history['accuracy'], label='Train', linewidth=2)
        axes[0].plot(history.history['val_accuracy'], label='Validation', linewidth=2)
        axes[0].set_title(f'{model_name} - Accuracy', fontsize=14)
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Accuracy')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Loss
        axes[1].plot(history.history['loss'], label='Train', linewidth=2)
        axes[1].plot(history.history['val_loss'], label='Validation', linewidth=2)
        axes[1].set_title(f'{model_name} - Loss', fontsize=14)
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Loss')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{self.save_path}{model_name}_training_curves.png', dpi=300)
        plt.show()
    
    def plot_confusion_matrix(self, y_true, y_pred, class_names, model_name):
        """
        Plot confusion matrix
        """
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names)
        plt.title(f'{model_name} - Confusion Matrix', fontsize=14)
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(f'{self.save_path}{model_name}_confusion_matrix.png', dpi=300)
        plt.show()
    
    def plot_roc_curves(self, y_true, y_pred_proba, class_names, model_name):
        """
        Plot ROC curves for each class
        """
        n_classes = len(class_names)
        y_true_bin = label_binarize(y_true, classes=range(n_classes))
        
        # Calculate ROC for each class
        fpr, tpr, roc_auc = {}, {}, {}
        for i in range(n_classes):
            fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_pred_proba[:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])
        
        # Plot
        plt.figure(figsize=(12, 8))
        colors = plt.cm.tab10(np.linspace(0, 1, n_classes))
        
        for i, color in zip(range(n_classes), colors):
            plt.plot(fpr[i], tpr[i], color=color, linewidth=2,
                    label=f'{class_names[i]} (AUC = {roc_auc[i]:.3f})')
        
        plt.plot([0, 1], [0, 1], 'k--', linewidth=2)
        plt.xlim([0, 1])
        plt.ylim([0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title(f'{model_name} - ROC Curves', fontsize=14)
        plt.legend(loc='lower right', fontsize=9)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f'{self.save_path}{model_name}_roc_curves.png', dpi=300)
        plt.show()
        
        return roc_auc
    
    def plot_comparison(self, results_dict):
        """
        Plot comparative analysis bar charts
        """
        models = list(results_dict.keys())
        metrics = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro']
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        axes = axes.flatten()
        
        for idx, metric in enumerate(metrics):
            values = [results_dict[model][metric] for model in models]
            colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(models)))
            
            bars = axes[idx].bar(models, values, color=colors)
            axes[idx].set_title(metric.replace('_', ' ').title(), fontsize=12)
            axes[idx].set_ylabel('Score')
            axes[idx].set_ylim([0, 1])
            
            # Add value labels
            for bar, val in zip(bars, values):
                axes[idx].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                              f'{val:.3f}', ha='center', fontsize=10)
            
            axes[idx].tick_params(axis='x', rotation=30)
        
        plt.suptitle('Model Comparison', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'{self.save_path}model_comparison.png', dpi=300)
        plt.show()
    
    def save_results_table(self, results_dict):
        """
        Save results to CSV
        """
        import pandas as pd
        
        df = pd.DataFrame(results_dict).T
        df = df.round(4)
        
        print("\n" + "="*60)
        print("RESULTS COMPARISON TABLE")
        print("="*60)
        print(df.to_string())
        
        df.to_csv(f'{self.save_path}results_comparison.csv')
        print(f"\nResults saved to {self.save_path}results_comparison.csv")
        
        return df


# ============================================
# USAGE EXAMPLE
# ============================================

if __name__ == "__main__":
    print("This module contains training and evaluation classes.")
    print("Use main.py to run the complete experiment.")