import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import accuracy_score

from config.config import MODEL_PATH, RANDOM_STATE
from src.logger import get_logger

logger = get_logger(__name__)


class ModelTrainer:
    """
    Trains multiple classification models and selects
    the best-performing model based on test accuracy.
    """

    def __init__(self):

        self.models = {

            "Logistic Regression": LogisticRegression(
                max_iter=1000,
                random_state=RANDOM_STATE
            ),

            "Decision Tree": DecisionTreeClassifier(
                random_state=RANDOM_STATE
            ),

            "Random Forest": RandomForestClassifier(
                n_estimators=300,
                random_state=RANDOM_STATE
            ),

            "Gradient Boosting": GradientBoostingClassifier(
                random_state=RANDOM_STATE
            ),

            "KNN": KNeighborsClassifier(
                n_neighbors=5
            )

        }

    def train_models(
        self,
        X_train,
        X_test,
        y_train,
        y_test
    ):
        """
        Train all models and return the best model.

        Returns
        -------
        tuple
            (best_model, leaderboard_dataframe)
        """

        logger.info("Training machine learning models...")

        results = []

        best_model = None
        best_score = 0.0

        for name, model in self.models.items():

            logger.info(f"Training {name}")

            model.fit(X_train, y_train)

            predictions = model.predict(X_test)

            accuracy = accuracy_score(
                y_test,
                predictions
            )

            logger.info(
                f"{name} Accuracy : {accuracy:.4f}"
            )

            results.append({

                "Model": name,
                "Accuracy": round(accuracy, 4)

            })

            if accuracy > best_score:

                best_score = accuracy
                best_model = model

        leaderboard = (
            pd.DataFrame(results)
            .sort_values(
                by="Accuracy",
                ascending=False
            )
            .reset_index(drop=True)
        )

        joblib.dump(
            best_model,
            MODEL_PATH
        )

        logger.info(
            f"Best model saved to {MODEL_PATH}"
        )

        logger.info(
            f"Best Accuracy : {best_score:.4f}"
        )

        return best_model, leaderboard

    @staticmethod
    def load_model():
        """
        Load the trained model.
        """

        logger.info("Loading trained model...")

        return joblib.load(MODEL_PATH)