import logging
import os
import joblib
from sklearn.neural_network import MLPClassifier

logger = logging.getLogger(__name__)
MODELS_DIR = "models"


def build_model(hidden_layer_sizes: tuple = (3,),
                activation: str = 'relu',
                batch_size: int = 50,
                max_iter: int = 200,
                random_state: int = 123) -> MLPClassifier:
   
    model = MLPClassifier(
        hidden_layer_sizes=hidden_layer_sizes,
        activation=activation,
        batch_size=batch_size,
        max_iter=max_iter,
        random_state=random_state
    )
    logger.info(
        f"MLP model built: layers={hidden_layer_sizes}, "
        f"activation={activation}, batch={batch_size}, iter={max_iter}"
    )
    return model


def train_model(model, xtrain, ytrain):
    try:
        model.fit(xtrain, ytrain)

        # Check if model actually converged within max_iter
        if model.n_iter_ == model.max_iter:
            logger.warning(
                f"Model reached max_iter={model.max_iter} without converging. "
                "Consider increasing max_iter."
            )
        logger.info(
            f"Training complete. Iterations: {model.n_iter_}, "
            f"Final loss: {model.loss_:.4f}"
        )
        return model
    except Exception as e:
        logger.error(f"Training failed: {e}")
        raise


def save_model(model: MLPClassifier,
               filename: str = "mlp_model.pkl"):
    try:
        os.makedirs(MODELS_DIR, exist_ok=True)
        path = os.path.join(MODELS_DIR, filename)
        joblib.dump(model, path)
        logger.info(f"Model saved: {path}")
    except Exception as e:
        logger.error(f"Failed to save model: {e}")
        raise


def train_pipeline(xtrain, ytrain,
                   hidden_layer_sizes: tuple = (3,),
                   activation: str = 'relu') -> MLPClassifier:
    
    model = build_model(
        hidden_layer_sizes=hidden_layer_sizes,
        activation=activation
    )
    model = train_model(model, xtrain, ytrain)
    save_model(model)
    return model