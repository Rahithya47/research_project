"""
=============================================================================
MAIN EXECUTION FILE
=============================================================================
Author: [Your Name]
Date: [Date]
Research Title: Enhanced Hybrid CNN-Transformer Network for Image Classification
=============================================================================
"""

import os
import numpy as np
import tensorflow as tf

# Import our modules
from data_preprocessing import DataPreprocessor
from models import (
    build_enhct_net,
    build_simple_cnn,
    build_resnet50_baseline,
    compile_model
)
from train_evaluate import ModelTrainer, ModelEvaluator, ResultVisualizer

# Set random seeds
np.random.seed(42)
tf.random.set_seed(42)


def main():
    """
    Main function to run the complete experiment
    """
    
    # ===== CONFIGURATION =====
    IMAGE_SIZE = (64, 64)  # Reduced for smoke test to avoid OOM
    BATCH_SIZE = 16  # Reduced batch size for faster run
    NUM_CLASSES = 10
    EPOCHS = 1  # Single epoch for fastest smoke test
    LEARNING_RATE = 1e-4
    
    # Create directories
    os.makedirs('./results/', exist_ok=True)
    os.makedirs('./models/', exist_ok=True)
    
    print("="*60)
    print("EnHCT-Net: Enhanced Hybrid CNN-Transformer Network")
    print("Image Classification Research Project")
    print("="*60)
    
    # ===== STEP 1: DATA PREPROCESSING =====
    print("\n[STEP 1] Loading and Preprocessing Data...")
    
    preprocessor = DataPreprocessor(
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        num_classes=NUM_CLASSES
    )
    
    # Load CIFAR-10
    (x_train, y_train), (x_test, y_test) = preprocessor.load_cifar10()
    
    # Preprocess
    x_train, y_train_oh, x_test, y_test_oh, y_train_labels, y_test_labels = \
        preprocessor.preprocess_data(x_train, y_train, x_test, y_test)

    # --- QUICK SMOKE TEST: use smaller subset to speed up training ---
    SMOKE_TRAIN_SAMPLES = 1000
    SMOKE_TEST_SAMPLES = 200
    print(f"Using smaller subset for smoke test: {SMOKE_TRAIN_SAMPLES} train, {SMOKE_TEST_SAMPLES} test")
    x_train = x_train[:SMOKE_TRAIN_SAMPLES]
    y_train_oh = y_train_oh[:SMOKE_TRAIN_SAMPLES]
    y_train_labels = y_train_labels[:SMOKE_TRAIN_SAMPLES]

    x_test = x_test[:SMOKE_TEST_SAMPLES]
    y_test_oh = y_test_oh[:SMOKE_TEST_SAMPLES]
    y_test_labels = y_test_labels[:SMOKE_TEST_SAMPLES]

    # Split train/validation
    x_train, x_val, y_train_oh, y_val_oh = preprocessor.split_train_val(x_train, y_train_oh)
    
    # Visualize samples
    preprocessor.visualize_samples(x_train, y_train_oh, save_path='./results/sample_images.png')
    
    input_shape = x_train.shape[1:]
    print(f"\nInput shape: {input_shape}")
    
    # ===== STEP 2: BUILD MODELS =====
    print("\n[STEP 2] Building Models...")
    
    # Proposed Model
    print("\nBuilding EnHCT-Net (Proposed)...")
    enhct_model = build_enhct_net(input_shape, NUM_CLASSES)
    enhct_model = compile_model(enhct_model, LEARNING_RATE)
    print(f"EnHCT-Net parameters: {enhct_model.count_params():,}")
    
    # Baseline 1: Simple CNN
    print("\nBuilding Simple CNN (Baseline)...")
    simple_cnn = build_simple_cnn(input_shape, NUM_CLASSES)
    simple_cnn = compile_model(simple_cnn, LEARNING_RATE)
    print(f"Simple CNN parameters: {simple_cnn.count_params():,}")
    
    # Baseline 2: ResNet50
    print("\nBuilding ResNet50 (Baseline)...")
    resnet_model = build_resnet50_baseline(input_shape, NUM_CLASSES)
    resnet_model = compile_model(resnet_model, LEARNING_RATE)
    print(f"ResNet50 parameters: {resnet_model.count_params():,}")
    
    # ===== STEP 3: TRAINING =====
    print("\n[STEP 3] Training Models...")
    
    trainer = ModelTrainer(epochs=EPOCHS, batch_size=BATCH_SIZE, patience=10)
    evaluator = ModelEvaluator(class_names=preprocessor.class_names)
    visualizer = ResultVisualizer(save_path='./results/')
    
    all_results = {}
    
    # Train EnHCT-Net (Proposed)
    print("\n>>> Training EnHCT-Net...")
    history_enhct = trainer.train(
        enhct_model, x_train, y_train_oh, x_val, y_val_oh,
        model_name='EnHCT_Net'
    )
    visualizer.plot_training_curves(history_enhct, 'EnHCT-Net')
    
    metrics_enhct, y_pred_enhct, y_proba_enhct = evaluator.evaluate(
        enhct_model, x_test, y_test_oh, y_test_labels
    )
    all_results['EnHCT-Net (Proposed)'] = metrics_enhct
    
    # Train Simple CNN
    print("\n>>> Training Simple CNN...")
    trainer.epochs = 30  # Fewer epochs for baseline
    history_simple = trainer.train(
        simple_cnn, x_train, y_train_oh, x_val, y_val_oh,
        model_name='Simple_CNN'
    )
    visualizer.plot_training_curves(history_simple, 'Simple-CNN')
    
    metrics_simple, y_pred_simple, y_proba_simple = evaluator.evaluate(
        simple_cnn, x_test, y_test_oh, y_test_labels
    )
    all_results['Simple CNN'] = metrics_simple
    
    # Train ResNet50
    print("\n>>> Training ResNet50...")
    history_resnet = trainer.train(
        resnet_model, x_train, y_train_oh, x_val, y_val_oh,
        model_name='ResNet50'
    )
    visualizer.plot_training_curves(history_resnet, 'ResNet50')
    
    metrics_resnet, y_pred_resnet, y_proba_resnet = evaluator.evaluate(
        resnet_model, x_test, y_test_oh, y_test_labels
    )
    all_results['ResNet50'] = metrics_resnet
    
    # ===== STEP 4: VISUALIZATION =====
    print("\n[STEP 4] Generating Visualizations...")
    
    # Confusion matrix for proposed model
    visualizer.plot_confusion_matrix(
        y_test_labels, y_pred_enhct,
        preprocessor.class_names, 'EnHCT-Net'
    )
    
    # ROC curves for proposed model
    visualizer.plot_roc_curves(
        y_test_labels, y_proba_enhct,
        preprocessor.class_names, 'EnHCT-Net'
    )
    
    # Comparative analysis
    visualizer.plot_comparison(all_results)
    visualizer.save_results_table(all_results)
    
    # ===== STEP 5: SAVE MODELS =====
    print("\n[STEP 5] Saving Models...")
    enhct_model.save('./models/EnHCT_Net_final.h5')
    print("Model saved to ./models/EnHCT_Net_final.h5")
    
    # ===== SUMMARY =====
    print("\n" + "="*60)
    print("EXPERIMENT COMPLETED!")
    print("="*60)
    print(f"Results saved to: ./results/")
    print(f"Models saved to: ./models/")
    print("\nBest Model Performance (EnHCT-Net):")
    print(f"  Accuracy: {metrics_enhct['accuracy']:.4f}")
    print(f"  F1-Score: {metrics_enhct['f1_macro']:.4f}")
    
    return all_results


if __name__ == "__main__":
    results = main()
