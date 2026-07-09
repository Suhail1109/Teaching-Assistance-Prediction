import pandas as pd

from src.model import ModelTrainer
from src.preprocessing import DataPreprocessor


class Predictor:
    """
    Prediction class for Teaching Assistant Prediction.
    """

    def __init__(self):

        self.model = ModelTrainer.load_model()

        self.preprocessor = (
            DataPreprocessor.load_preprocessor()
        )

        self.labels = (
            DataPreprocessor.load_labels()
        )

    def predict(
        self,
        english_speaker,
        course_instructor,
        course,
        semester_type,
        class_size
    ):
        """
        Predict teaching assistant performance.
        """

        input_df = pd.DataFrame(
            {
                "English_Speaker": [english_speaker],
                "Course_Instructor": [course_instructor],
                "Course": [course],
                "Semester_Type": [semester_type],
                "Class_Size": [class_size],
            }
        )

        processed = self.preprocessor.transform(
            input_df
        )

        prediction = self.model.predict(processed)[0]

        return int(prediction)