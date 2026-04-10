from src.utils import setup_logging, ensure_directories
from src.preprocessing import preprocess_pipeline
from src.train import train_pipeline
from src.evaluate import evaluate_model, plot_loss_curve, plot_confusion_matrix
from src.utils import setup_logging, ensure_directories

def main():
    # ✅ ALWAYS call these two lines first
    setup_logging(log_filename="training.log")
    ensure_directories()


def main():
    setup_logging()
    ensure_directories()

    # Step 1: Preprocess
    print("\n🔄 Running preprocessing pipeline...")
    xtrain, xtest, ytrain, ytest, feature_cols = preprocess_pipeline(
        "data/Admission.csv", threshold=0.8
    )
    print(f"   Train size: {len(ytrain)}, Test size: {len(ytest)}")
    print(f"   Features: {len(feature_cols)} columns after encoding")

    # Step 2: Train
    print("\n🧠 Training Neural Network...")
    model = train_pipeline(
        xtrain, ytrain,
        hidden_layer_sizes=(3,),
        activation='relu'
    )

    # Step 3: Evaluate
    print("\n📊 Evaluating model...")
    results = evaluate_model(model, xtrain, ytrain, xtest, ytest)

    # Step 4: Plot loss curve
    plot_loss_curve(model, save_path="logs/loss_curve.png")
    plot_confusion_matrix(
        results['confusion_matrix'],
        save_path="logs/confusion_matrix.png"
    )

    # Step 5: Check if success criteria is met
    test_acc = results['test_accuracy']
    if test_acc >= 0.90:
        print(f"\n✅ SUCCESS: Test accuracy {test_acc*100:.1f}% meets the 90% target!")
    else:
        print(f"\n⚠️  Test accuracy {test_acc*100:.1f}% is below 90% target.")
        print("   Try: more neurons, more layers, or 'tanh' activation.")

    print("\n✅ Pipeline complete. Models saved to models/")


if __name__ == "__main__":
    main()