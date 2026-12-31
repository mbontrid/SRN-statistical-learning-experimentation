"""Turn the lab's Excel files into the tidy CSV files the notebook reads.

Run `uv run srn-data` after changing anything in data/input/.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "input"
PUBLIC_DIR = ROOT / "notebooks" / "public"

# Two runs share a screen layout if every target moved by less than this (pixels).
# Neighbouring targets are more than 80 pixels apart.
SAME_LAYOUT_PX = 45


def load_tr24(path: Path = RAW_DIR / "Results_TR_24.xls") -> pd.DataFrame:
    """Load the clicks and reaction times of Results_TR_24.xls, one row per trial.

    The file has no participant column, and its trial counter restarts at every *session*.
    Participants are told apart by their screen layout: each one kept the same
    letter-to-position assignment through all their sessions.

    Returns:
        Columns participant, session, trial (all from 1), label, rt (ms), x and y (pixels).
    """
    df = pd.read_excel(
        path,
        sheet_name="data",
        usecols=["Trial", "ResponseLabel", "Time", "x", "y"],
        engine="calamine",
    ).rename(columns={"Trial": "trial", "ResponseLabel": "label", "Time": "rt"})
    df["label"] = df["label"].astype(str)  # one of the letters is the number 0

    run = (df["trial"] == 1).cumsum() - 1
    layout = df.groupby([run.rename("run"), "label"])[["x", "y"]].median().unstack("label")
    shift = layout.diff().abs().max(axis=1, skipna=False)
    new_participant = ~(shift < SAME_LAYOUT_PX)  # also true for the first run
    participant = new_participant.cumsum()
    session = participant.groupby(participant).cumcount() + 1

    df["participant"] = run.map(participant)
    df["session"] = run.map(session)
    return df[["participant", "session", "trial", "label", "rt", "x", "y"]]


def load_stim_s1(path: Path = RAW_DIR / "stim_Learning_S1.xlsx") -> pd.DataFrame:
    """Load the stimuli of stim_Learning_S1.xlsx, one row per item, in presentation order.

    Returns:
        Columns participant, language (1: two-item words, 2: three-item words), word,
        position in the word (from 1) and item.
    """
    df = pd.read_excel(
        path,
        sheet_name="Sheet 1",
        usecols=["Participant", "Sequence_id", "Position", "Sequence"],
        engine="calamine",
    )
    return pd.DataFrame({
        "participant": df["Participant"],
        "language": df["Sequence_id"] // 100,  # words are numbered 101-104, then 201-204
        "word": df["Sequence_id"],
        "position": df["Position"].str.removeprefix("Pos_").astype(int),
        "item": df["Sequence"],
    })


def as_streams(df: pd.DataFrame, column: str = "label") -> tuple[np.ndarray, np.ndarray]:
    """Encode each participant's whole stream as integers, across sessions.

    Returns:
        An array (participants, trials) of codes, and the symbols those codes stand for.
    """
    symbols, codes = np.unique(df[column], return_inverse=True)
    lengths = df.groupby("participant").size()
    if lengths.nunique() != 1:
        raise ValueError(f"Participants have different numbers of trials: {lengths.to_dict()}")
    return codes.reshape(len(lengths), -1), symbols


def main() -> None:
    """Write the CSV files used by the notebook."""
    PUBLIC_DIR.mkdir(parents=True, exist_ok=True)
    for name, df in {"tr24.csv": load_tr24(), "stim_s1.csv": load_stim_s1()}.items():
        df.to_csv(PUBLIC_DIR / name, index=False)
        print(f"{PUBLIC_DIR / name}: {len(df)} rows")
