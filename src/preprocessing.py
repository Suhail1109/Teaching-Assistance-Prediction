import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from config.config import (
    PREPROCESSOR_PATH,
    LABEL_ENCODER_PATH
)

from src.logger import get_logger

logger = get_logger(__name__)


class DataPreprocessor:
    """
    Handles preprocessing for the Teaching Assistant dataset.
    """

    def __init__(self):

        # Original dataset has no headers.
        # Assign meaningful column names.

        self.column_names = [
            "English_Speaker",
            "Course_Instructor",
            "Course",
            "Semester_Type",
            "Class_Size",
            "Class"
        ]

        self.categorical_features = [
            "English_Speaker",
            "Course_Instructor",
            "Course",
            "Semester_Type"
        ]

        self.numerical_features = [
            "Class_Size"
        ]

    def rename_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Rename dataset columns.
        """

        logger.info("Renaming dataset columns...")

        df = df.copy()
        df.columns = self.column_names

        return df

    def split_features_target(
        self,
        df: pd.DataFrame
    ):
        """
        Split dataframe into X and y.
        """

        X = df.drop(columns=["Class"])

        y = df["Class"]

        return X, y

    def build_preprocessor(self):
        """
        Create preprocessing pipeline.
        """

        logger.info("Building preprocessing pipeline...")

        categorical_transformer = Pipeline(
            steps=[
                (
                    "encoder",
                    OrdinalEncoder(
                        handle_unknown="use_encoded_value",
                        unknown_value=-1
                    )
                )
            ]
        )

        preprocessor = ColumnTransformer(
            transformers=[
                (
                    "categorical",
                    categorical_transformer,
                    self.categorical_features
                )
            ],
            remainder="passthrough"
        )

        return preprocessor

    def fit_transform(
        self,
        X_train,
        y_train
    ):
        """
        Fit preprocessing pipeline.
        """

        logger.info("Fitting preprocessing pipeline...")

        preprocessor = self.build_preprocessor()

        X_train_processed = preprocessor.fit_transform(X_train)

        joblib.dump(
            preprocessor,
            PREPROCESSOR_PATH
        )

        logger.info(
            f"Preprocessor saved to {PREPROCESSOR_PATH}"
        )

        joblib.dump(
            sorted(y_train.unique()),
            LABEL_ENCODER_PATH
        )

        logger.info(
            f"Class labels saved to {LABEL_ENCODER_PATH}"
        )

        return X_train_processed, preprocessor

    @staticmethod
    def transform(
        preprocessor,
        X_test
    ):
        """
        Transform unseen data.
        """

        logger.info("Transforming dataset...")

        return preprocessor.transform(X_test)

    @staticmethod
    def load_preprocessor():
        """
        Load saved preprocessing pipeline.
        """

        logger.info("Loading preprocessing pipeline...")

        return joblib.load(PREPROCESSOR_PATH)

    @staticmethod
    def load_labels():
        """
        Load class labels.
        """

        return joblib.load(LABEL_ENCODER_PATH)