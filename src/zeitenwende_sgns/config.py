from pathlib import Path
from typing import Literal, NamedTuple

Period = Literal["year", "half", "quarter"]


class SourceGroup(NamedTuple):
    """Sources that `split` combines into one corpus, limited to `years`"""

    sources: tuple[str, ...]
    years: range


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
PDF_DIR = DATA_DIR / "pdfs"
RAW_DIR = DATA_DIR / "raw"
PREPROCESSED_DIR = DATA_DIR / "preprocessed"
CORPUS_DIR = DATA_DIR / "corpus"
MODELS_DIR = DATA_DIR / "models"
ALIGNED_DIR = DATA_DIR / "aligned"
VSV_DIR = DATA_DIR / "vsv"

RESOURCES_DIR = PROJECT_ROOT / "resources"

TARGETS_PATH = RESOURCES_DIR / "zielwoerter.txt"
LEMMA_OVERRIDES_PATH = RESOURCES_DIR / "lemma_overrides.tsv"

SOURCE_GROUPS = {
    # Newspapers with every quarter from 2016 to 2025, so that all years of the
    # combined corpus have the same mix of sources
    "news": SourceGroup(
        sources=(
            "Work_Augsburger_Allgemeine",
            "Work_Bild_DE",
            "Work_FAZ_Rhein-Main",
            "Work_Freie_Presse_Chemnitzer_Zeitung",
            "Work_Giessener_Anzeiger",
            "Work_Handelsblatt",
            "Work_Junge_Welt",
            "Work_Magdeburger_Volksstimme",
            "Work_Muenchner_Merkur",
            "Work_Nuernberger_Nachrichten_A",
            "Work_Osnabruecker_Zeitung",
            "Work_Ostsee_Zeitung",
            "Work_Rheinische_Post_DE",
            "Work_Rheinlandpfalz_Ludwigshafen_Rundschau",
            "Work_SZ_Stadtausgabe",
            "Work_Stuttgarter_Zeitung_Stadt",
            "Work_Tagesspiegel",
            "Work_Tageszeitung",
            "Work_Thüringer_Allgemeine_Erfurt",
            "Work_Welt",
            "Work_Weser_Kurier",
        ),
        years=range(2016, 2026),
    ),
}
