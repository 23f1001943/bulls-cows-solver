
import os
import hmac
import hashlib
import itertools

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

app = FastAPI(title="Bulls and Cows Deductive Solver")

# All 4-digit arrangements with distinct digits.
ALL_GUESSES = np.array(
    list(itertools.permutations(range(10), 4)),
    dtype=np.int8
)

# A bitmask represents the digits contained in a guess.
MASKS = np.zeros(len(ALL_GUESSES), dtype=np.int16)

for i, guess in enumerate(ALL_GUESSES):
    mask = 0
    for digit in guess:
        mask |= 1 << int(digit)
    MASKS[i] = mask

# Number of set bits for every possible 10-bit mask.
POPCOUNT = np.array(
    [bin(i).count("1") for i in range(1024)],
    dtype=np.int8
)

GUESS_INDEX = {
    tuple(int(d) for d in guess): i
    for i, guess in enumerate(ALL_GUESSES)
}

GUESS_INDEX_MASK = {
    tuple(int(d) for d in guess): int(MASKS[i])
    for i, guess in enumerate(ALL_GUESSES)
}


class HistoryItem(BaseModel):
    guess: list[int] = Field(min_length=4, max_length=4)
    bulls: int = Field(ge=0, le=4)
    cows: int = Field(ge=0, le=4)


class GameRequest(BaseModel):
    game_id: str
    spec: dict
    history: list[HistoryItem]


def find_candidates(history):
    candidates = ALL_GUESSES
    candidate_masks = MASKS

    for item in history:
        guess = tuple(item.guess)

        if guess not in GUESS_INDEX:
            raise HTTPException(
                status_code=400,
                detail="Every guess must contain four distinct digits from 0 to 9"
            )

        if item.bulls + item.cows > 4:
            raise HTTPException(
                status_code=400,
                detail="Invalid Bulls and Cows feedback"
            )

        guess_array = np.array(guess, dtype=np.int8)

        # Calculate feedback against the CURRENT candidate set.
        bulls = np.sum(candidates == guess_array, axis=1)

        guess_mask = GUESS_INDEX_MASK[guess]
        common = POPCOUNT[candidate_masks & guess_mask]
        cows = common - bulls

        valid = (
            (bulls == item.bulls) &
            (cows == item.cows)
        )

        # IMPORTANT: Filter both arrays together.
        candidates = candidates[valid]
        candidate_masks = candidate_masks[valid]

        if len(candidates) == 0:
            raise HTTPException(
                status_code=422,
                detail="No secret is consistent with the supplied history"
            )

    return candidates


def choose_minimax_guess(candidates):
    if len(candidates) == 1:
        return [int(d) for d in candidates[0]]

    candidate_masks = np.array([
        GUESS_INDEX_MASK[tuple(int(d) for d in candidate)]
        for candidate in candidates
    ], dtype=np.int16)

    best_guess = None
    best_score = None

    # Evaluate every legal guess.
    for guess in ALL_GUESSES:
        guess_tuple = tuple(int(d) for d in guess)
        guess_mask = GUESS_INDEX_MASK[guess_tuple]

        bulls = np.sum(candidates == guess, axis=1)
        common = POPCOUNT[candidate_masks & guess_mask]
        cows = common - bulls

        feedback_codes = bulls * 5 + cows

        buckets = np.bincount(
            feedback_codes.astype(np.int16),
            minlength=25
        )

        worst_case = int(np.max(buckets))
        squared_total = int(np.sum(buckets * buckets))

        score = (worst_case, squared_total)

        if best_score is None or score < best_score:
            best_score = score
            best_guess = guess_tuple

            if worst_case <= 1:
                break

    return list(best_guess)


@app.get("/")
def health():
    return {
        "status": "ok",
        "service": "Bulls and Cows Solver",
        "possible_secrets": len(ALL_GUESSES)
    }


@app.post("/guess")
def next_guess(request: GameRequest):
    if request.spec.get("length") != 4:
        raise HTTPException(
            status_code=400,
            detail="Length must be 4"
        )

    if request.spec.get("symbols") != list(range(10)):
        raise HTTPException(
            status_code=400,
            detail="Symbols must be digits 0 through 9"
        )

    if request.spec.get("distinct") is not True:
        raise HTTPException(
            status_code=400,
            detail="Distinct digits must be enabled"
        )

    if not request.history:
        return {"guess": [0, 1, 2, 3]}

    candidates = find_candidates(request.history)
    guess = choose_minimax_guess(candidates)

    return {"guess": guess}


@app.get("/attest")
def attest(nonce: str = Query(..., min_length=1)):
    key = os.environ.get("ATTEST_KEY")

    if not key:
        raise HTTPException(
            status_code=500,
            detail="ATTEST_KEY environment variable is not configured"
        )

    proof = hmac.new(
        key.encode("utf-8"),
        nonce.encode("utf-8"),
        hashlib.sha256
    ).hexdigest()

    return {"proof": proof}
