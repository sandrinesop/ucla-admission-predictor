import logging
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix,
                              classification_report)

logger = logging.getLogger(__name__)


def evaluate_model(model, xtrain, ytrain,
                   xtest, ytest) -> dict:
   
    train_pred = model.predict(xtrain)
    test_pred = model.predict(xtest)

    train_acc = accuracy_score(ytrain, train_pred)
    test_acc = accuracy_score(ytest, test_pred)
    cm = confusion_matrix(ytest, test_pred)
    report = classification_report(ytest, test_pred, output_dict=True)

    logger.info(f"Train Accuracy: {train_acc:.4f}")
    logger.info(f"Test Accuracy:  {test_acc:.4f}")

    print("\n" + "="*45)
    print("  Neural Network Evaluation")
    print("="*45)
    print(f"  Train Accuracy : {train_acc:.4f} ({train_acc*100:.1f}%)")
    print(f"  Test Accuracy  : {test_acc:.4f} ({test_acc*100:.1f}%)")
    print(f"\n  Confusion Matrix:\n{cm}")

    # Check for overfitting
    gap = train_acc - test_acc
    if gap > 0.05:
        logger.warning(
            f"Possible overfitting: train-test gap = {gap:.4f}"
        )
        print(f"\n  ⚠️  Warning: Train/test gap = {gap:.2f} (possible overfit)")

    return {
        "train_accuracy": train_acc,
        "test_accuracy": test_acc,
        "confusion_matrix": cm,
        "report": report
    }


def plot_loss_curve(model, save_path: str = None):
    
    if not hasattr(model, 'loss_curve_'):
        raise AttributeError(
            "Model has no loss_curve_. Ensure model is trained."
        )

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(model.loss_curve_, color='steelblue', linewidth=2, label='Loss')
    ax.set_title('Neural Network Training Loss Curve', fontsize=14)
    ax.set_xlabel('Iterations (Epochs)')
    ax.set_ylabel('Loss')
    ax.legend()
    ax.grid(True, alpha=0.3)

    if save_path:
        fig.savefig(save_path)
        logger.info(f"Loss curve saved: {save_path}")

    return fig


def plot_confusion_matrix(cm, save_path: str = None):
   
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Not Admitted', 'Admitted'],
                yticklabels=['Not Admitted', 'Admitted'],
                ax=ax)
    ax.set_title('Confusion Matrix')
    ax.set_ylabel('Actual')
    ax.set_xlabel('Predicted')

    if save_path:
        fig.savefig(save_path)
        logger.info(f"Confusion matrix plot saved: {save_path}")

    return fig