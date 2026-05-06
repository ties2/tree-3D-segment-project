import os
import logging

class LoggerSingleton:
    _instance = None

    @staticmethod
    def get_logger(name="Peren2"):
        if LoggerSingleton._instance is None:
            LoggerSingleton.setup_logger()
        return logging.getLogger(name)

    @staticmethod
    def setup_logger():
        # Get directory from environment or fallback to project root
        working_dir = os.environ.get('PEREN_ROOT', os.getcwd())
        log_dir = os.path.join(working_dir, "logs")
        os.makedirs(log_dir, exist_ok=True)

        # FIXED FILENAME: No more timestamps in the name
        log_file = os.path.join(log_dir, "peren2_pipeline.log")

        # Configure Logging
        # 'a' mode means Append (adds to the end of the file instead of overwriting)
        file_handler = logging.FileHandler(log_file, mode='a')
        stream_handler = logging.StreamHandler()

        formatter = logging.Formatter('%(asctime)s [%(levelname)s] %(name)s: %(message)s')
        file_handler.setFormatter(formatter)
        stream_handler.setFormatter(formatter)

        root_logger = logging.getLogger()
        root_logger.setLevel(logging.INFO)

        # Avoid adding handlers multiple times if setup is called again
        if not root_logger.handlers:
            root_logger.addHandler(file_handler)
            root_logger.addHandler(stream_handler)

        LoggerSingleton._instance = True

def get_dataset_dir():
    """Returns the dataset directory from environment or defaults to PROJECT_ROOT/data"""
    # Look for PEREN_DATASET_DIR, then PEREN_ROOT/data, then local data/
    project_root = os.environ.get('PEREN_ROOT', os.getcwd())
    return os.environ.get('PEREN_DATASET_DIR', os.path.join(project_root, 'data'))

def get_model_dir():
    """Returns the models directory from environment or defaults to PROJECT_ROOT/models"""
    project_root = os.environ.get('PEREN_ROOT', os.getcwd())
    return os.environ.get('PEREN_MODELS_DIR', os.path.join(project_root, 'models'))