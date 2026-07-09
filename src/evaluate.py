import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from src.logger import get_logger

logger = get_logger(__name__)


class ModelEvaluator:
    """
    Evaluates classification models.
    """

    @staticmethod
    def evaluate(model, X_test, y_test):
        """
        Evaluate a trained model.

        Parameters
        ----------
        model : sklearn estimator
        X_test : array-like
        y_test : array-like

        Returns
        -------
        dict
        """

        logger.info("Evaluating model...")

        predictions = model.predict(X_test)

        accuracy = accuracy_score(
            y_test,
            predictions
        )

        precision = precision_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0
        )

        recall = recall_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0
        )

        cm = confusion_matrix(
            y_test,
            predictions
        )

        report = classification_report(
            y_test,
            predictions,
            output_dict=True,
            zero_division=0
        )

        logger.info(
            f"Accuracy : {accuracy:.4f}"
        )

        return {

            "Accuracy": round(accuracy, 4),
            "Precision": round(precision, 4),
            "Recall": round(recall, 4),
            "F1 Score": round(f1, 4),
            "Confusion Matrix": cm,
            "Classification Report": report,
            "Predictions": predictions

        }

    @staticmethod
    def classification_report_dataframe(report):
        """
        Convert classification report dictionary
        into a DataFrame.
        """

        return (
            pd.DataFrame(report)
            .transpose()
            .round(4)
        )

    @staticmethod
    def confusion_matrix_dataframe(cm):
        """
        Convert confusion matrix into a DataFrame.
        """

        return pd.DataFrame(cm)