import argparse
import hashlib
import unicodedata
from typing import get_args

from zeitenwende_sgns.config import Period


def create_doc_id(text: str) -> str:
    normalized = " ".join(unicodedata.normalize("NFC", text).lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def source_period_parser(description: str) -> argparse.ArgumentParser:
    """Command line parser for a pipeline step with the source and period it runs on"""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "source", help="a source such as cpp_bt, or a group from SOURCE_GROUPS"
    )
    parser.add_argument("period", choices=get_args(Period))
    return parser
