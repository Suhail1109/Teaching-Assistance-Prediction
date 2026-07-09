from sklearn.model_selection import train_test_split

from config.config import RANDOM_STATE, TEST_SIZE

from src.logger import get_logger
from src.data_loader import DataLoader
from src.preprocessing import DataPreprocessor
from src.model import ModelTrainer
from src.evaluate import ModelEvaluator

logger = get_logger(__name__)


class TrainingPipeline:

    def __init__(self):

        self.loader = DataLoader()
        self.preprocessor = DataPreprocessor()
        self.trainer = ModelTrainer()
        self.evaluator = ModelEvaluator()

    def run(self):
        """
        Execute the complete ML training pipeline.
        """

        logger.info("=" * 60)
        logger.info("Training Pipeline Started")
        logger.info("=" * 60)

        # --------------------------------------------------
        # Load Dataset
        # --------------------------------------------------

        df = self.loader.load_data()

        self.loader.validate_dataframe(df)

        # --------------------------------------------------
        # Rename Columns
        # --------------------------------------------------

        df = self.preprocessor.rename_columns(df)

        # --------------------------------------------------
        # Split Features & Target
        # --------------------------------------------------

        X, y = self.preprocessor.split_features_target(df)

        # --------------------------------------------------
        # Train Test Split
        # --------------------------------------------------

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=y
        )

        logger.info(f"Training Samples : {len(X_train)}")
        logger.info(f"Testing Samples  : {len(X_test)}")

        # --------------------------------------------------
        # Preprocessing
        # --------------------------------------------------

        X_train_processed, preprocessor = (
            self.preprocessor.fit_transform(
                X_train,
                y_train
            )
        )

        X_test_processed = self.preprocessor.transform(
            preprocessor,
            X_test
        )

        # --------------------------------------------------
        # Model Training
        # --------------------------------------------------

        best_model, leaderboard = self.trainer.train_models(
            X_train_processed,
            X_test_processed,
            y_train,
            y_test
        )

        # --------------------------------------------------
        # Evaluation
        # --------------------------------------------------

        metrics = self.evaluator.evaluate(
            best_model,
            X_test_processed,
            y_test
        )

        # --------------------------------------------------
        # Display Results
        # --------------------------------------------------

        logger.info("=" * 60)
        logger.info("MODEL LEADERBOARD")
        logger.info("=" * 60)

        print("\n")
        print("=" * 70)
        print("MODEL LEADERBOARD")
        print("=" * 70)
        print(leaderboard)
        print("=" * 70)

        print("\nPerformance Metrics\n")

        print(f"Accuracy : {metrics['Accuracy']:.4f}")
        print(f"Precision: {metrics['Precision']:.4f}")
        print(f"Recall   : {metrics['Recall']:.4f}")
        print(f"F1 Score : {metrics['F1 Score']:.4f}")

        logger.info("=" * 60)
        logger.info("Training Completed Successfully")
        logger.info("=" * 60)

        return {
            "leaderboard": leaderboard,
            "metrics": metrics,
            "model": best_model
        }


if __name__ == "__main__":

    pipeline = TrainingPipeline()

    pipeline.run()