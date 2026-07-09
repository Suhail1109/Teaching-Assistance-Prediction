from pathlib import Path
import pandas as pd

from config.config import DATASET_PATH
from src.logger import get_logger

logger = get_logger(__name__)


class DataLoader:
    """
    Loads and validates the Teaching Assistant dataset.
    """

    def __init__(self, dataset_path: Path = DATASET_PATH):
        self.dataset_path = Path(dataset_path)

    def load_data(self) -> pd.DataFrame:
        """
        Load the dataset.

        Returns
        -------
        pd.DataFrame
            Loaded dataset.
        """

        logger.info("Loading dataset...")

        if not self.dataset_path.exists():
            logger.error(f"Dataset not found: {self.dataset_path}")
            raise FileNotFoundError(
                f"Dataset not found at:\n{self.dataset_path}"
            )

        try:
            df = pd.read_csv(self.dataset_path)

            logger.info(
                f"Dataset loaded successfully "
                f"({df.shape[0]} rows, {df.shape[1]} columns)"
            )

            return df

        except Exception as e:
            logger.exception("Failed to load dataset.")
            raise e

    @staticmethod
    def validate_dataframe(df: pd.DataFrame) -> None:
        """
        Validate the loaded dataframe.

        Raises
        ------
        ValueError
        """

        logger.info("Validating dataset...")

        if df.empty:
            logger.error("Dataset is empty.")
            raise ValueError("Dataset is empty.")

        if df.columns.duplicated().any():
            duplicates = df.columns[df.columns.duplicated()].tolist()
            logger.error(f"Duplicate columns found: {duplicates}")
            raise ValueError(
                f"Duplicate columns detected: {duplicates}"
            )

        logger.info("Dataset validation completed successfully.")

    @staticmethod
    def dataset_summary(df: pd.DataFrame) -> dict:
        """
        Generate dataset summary.

        Returns
        -------
        dict
        """

        logger.info("Generating dataset summary...")

        summary = {
            "Rows": df.shape[0],
            "Columns": df.shape[1],
            "Missing Values": int(df.isnull().sum().sum()),
            "Duplicate Rows": int(df.duplicated().sum()),
            "Memory Usage (MB)": round(
                df.memory_usage(deep=True).sum() / 1024**2,
                2,
            ),
        }

        return summary

    @staticmethod
    def data_types(df: pd.DataFrame) -> pd.DataFrame:
        """
        Return column data types.
        """

        return pd.DataFrame(
            {
                "Column": df.columns,
                "Data Type": df.dtypes.astype(str),
            }
        )

    @staticmethod
    def missing_values(df: pd.DataFrame) -> pd.DataFrame:
        """
        Return missing value report.
        """

        report = pd.DataFrame(
            {
                "Column": df.columns,
                "Missing Values": df.isnull().sum().values,
                "Percentage": (
                    df.isnull().mean() * 100
                ).round(2).values,
            }
        )

        return report.sort_values(
            by="Missing Values",
            ascending=False
        )

    @staticmethod
    def numerical_summary(df: pd.DataFrame) -> pd.DataFrame:
        """
        Summary statistics of numerical columns.
        """

        return df.describe().T.round(2)

    @staticmethod
    def categorical_summary(df: pd.DataFrame) -> dict:
        """
        Frequency table for categorical columns.
        """

        categorical_columns = df.select_dtypes(
            include=["object", "category"]
        ).columns

        summary = {}

        for column in categorical_columns:
            summary[column] = df[column].value_counts()

        return summary