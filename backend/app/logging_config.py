import logging
import sys
from datetime import datetime
import pytz


SERVICE_NAME = "christianity-ai"


class CustomFormatter(logging.Formatter):
    """Matches the reference log format exactly."""

    def format(self, record: logging.LogRecord) -> str:
        ist = pytz.timezone("Asia/Kolkata")
        ts = datetime.fromtimestamp(record.created, tz=ist).strftime(
            "%Y-%m-%d %H:%M:%S.%f"
        )[:-3]
        service = SERVICE_NAME.ljust(15)
        level = record.levelname.ljust(8)
        logger_name = record.name.ljust(28)
        return f"{service} | {ts} IST | {level} | {logger_name} | {record.getMessage()}"


def setup_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(CustomFormatter())
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(getattr(logging, level.upper()))

    # Silence noisy libs
    for noisy in ("httpx", "httpcore", "urllib3", "openai", "sentence_transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)