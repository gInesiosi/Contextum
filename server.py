import json
import random
import uuid
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
LEXICON_PATH = BASE_DIR / "dati" / "lexicon.json"
VECTORS_PATH = BASE_DIR / "dati" / "lemma_vectors.npz"
INDEX_PATH = BASE_DIR / "dati" / "lemma_index.json"
WEB_DIR = BASE_DIR / "web"

app = FastAPI(title="Contextum Alpha")


def normalize_lemma(word: str) -> str:
    return word.strip().lower().replace("j", "i").replace("v", "u")


class Engine:
    def __init__(self) -> None:
        lex_data = json.loads(LEXICON_PATH.read_text(encoding="utf-8"))
        idx_data = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
        self.matrix = np.load(VECTORS_PATH)["embeddings"].astype(np.float32)

        self.lemmas: list[str] = idx_data["lemmas"]
        self.lemma_to_idx: dict[str, int] = {w: i for i, w in enumerate(self.lemmas)}
        self.meta_by_lemma: dict[str, dict] = {
            item["lemma"]: item for item in lex_data["lexicon"]
        }
        self.games: dict[str, dict] = {}

    def resolve_lemma(self, raw_word: str) -> str | None:
        norm = normalize_lemma(raw_word)
        if norm in self.lemma_to_idx:
            return norm
        alt = raw_word.strip().lower().replace("j", "i")
        if alt in self.lemma_to_idx:
            return alt
        return None

    def pick_secret(self, diff: int, allow_propn: bool = False, min_freq: int = 5) -> str:
        base_candidates = []
        filtered_candidates = []
        for w in self.lemmas:
            info = self.meta_by_lemma.get(w, {})
            if info.get("difficulty") != diff:
                continue
            if not allow_propn and info.get("pos") == "PROPN":
                continue
            base_candidates.append(w)
            freq = info.get("freq")
            if isinstance(freq, (int, float)) and freq >= min_freq:
                filtered_candidates.append(w)

        if filtered_candidates:
            return random.choice(filtered_candidates)
        if base_candidates:
            return random.choice(base_candidates)
        raise RuntimeError("No lemmas available for this difficulty.")

    def create_game(self, diff: int = 1, secret: str | None = None) -> dict:
        if secret:
            secret_norm = self.resolve_lemma(secret)
            if not secret_norm:
                raise ValueError(f"'{secret.strip().lower()}' is not in the vocabulary.")
        else:
            secret_norm = self.pick_secret(diff=diff, allow_propn=False)

        secret_idx = self.lemma_to_idx[secret_norm]
        scores = self.matrix @ self.matrix[secret_idx]
        order = np.argsort(-scores)
        ranks = np.empty_like(order)
        ranks[order] = np.arange(1, len(order) + 1)

        game_id = str(uuid.uuid4())
        state = {
            "id": game_id,
            "diff": diff,
            "secret": secret_norm,
            "scores": scores,
            "order": order,
            "ranks": ranks,
            "guesses": {},      # lemma -> {"rank": int, "sim": float, "is_hint": bool}
            "hints_used": 0,
            "won": False,
            "given_up": False,
        }
        self.games[game_id] = state
        return self.serialize_state(state)

    def serialize_state(self, state: dict, reveal: bool = False) -> dict:
        guesses_list = [
            {
                "word": w,
                "rank": data["rank"],
                "sim": round(data["sim"], 3),
                "is_hint": data["is_hint"],
            }
            for w, data in state["guesses"].items()
        ]
        guesses_list.sort(key=lambda x: x["rank"])

        secret_info = self.meta_by_lemma.get(state["secret"], {})
        payload = {
            "game_id": state["id"],
            "diff": state["diff"],
            "vocab_size": len(self.lemmas),
            "attempts": sum(1 for g in state["guesses"].values() if not g["is_hint"]),
            "hints_used": state["hints_used"],
            "won": state["won"],
            "given_up": state["given_up"],
            "guesses": guesses_list,
        }
        if reveal or state["won"] or state["given_up"]:
            payload["secret"] = state["secret"]
            payload["pos"] = secret_info.get("pos")
            payload["freq"] = secret_info.get("freq")
            payload["example"] = secret_info.get("example")
        return payload

    def get_game(self, game_id: str) -> dict:
        state = self.games.get(game_id)
        if not state:
            raise KeyError("Game not found.")
        return state

    def guess(self, game_id: str, raw_word: str) -> dict:
        state = self.get_game(game_id)
        cleaned = raw_word.strip()
        if not cleaned:
            raise ValueError("Please enter a lemma.")
        word = self.resolve_lemma(cleaned)
        if not word:
            raise LookupError(f"'{normalize_lemma(cleaned)}' is not in Caesar's playable vocabulary.")

        idx = self.lemma_to_idx[word]
        rank = int(state["ranks"][idx])
        sim = float(state["scores"][idx])

        prev = state["guesses"].get(word)
        state["guesses"][word] = {
            "rank": rank,
            "sim": sim,
            "is_hint": prev["is_hint"] if prev else False,
        }
        if rank == 1:
            state["won"] = True

        out = self.serialize_state(state)
        out["last_guess"] = {"word": word, "rank": rank, "sim": round(sim, 3)}
        return out

    def hint(self, game_id: str) -> dict:
        state = self.get_game(game_id)
        if state["won"] or state["given_up"]:
            return self.serialize_state(state)

        order = state["order"]
        ranks = state["ranks"]
        scores = state["scores"]
        guesses = state["guesses"]

        best_so_far = min((d["rank"] for d in guesses.values()), default=len(order))
        target_bands = [600, 250, 80, 25]
        target_rank = target_bands[min(state["hints_used"], len(target_bands) - 1)]
        if best_so_far < target_rank:
            target_rank = max(5, best_so_far // 2)

        chosen_idx = None
        for pos in range(target_rank - 1, 0, -1):
            cand_idx = int(order[pos])
            cand_word = self.lemmas[cand_idx]
            cand_pos = self.meta_by_lemma.get(cand_word, {}).get("pos")
            if cand_word not in guesses and cand_pos != "PROPN":
                chosen_idx = cand_idx
                break

        if chosen_idx is None:
            out = self.serialize_state(state)
            out["hint_message"] = "No more useful hints available."
            return out

        w = self.lemmas[chosen_idx]
        r = int(ranks[chosen_idx])
        s = float(scores[chosen_idx])
        state["guesses"][w] = {"rank": r, "sim": s, "is_hint": True}
        state["hints_used"] += 1

        out = self.serialize_state(state)
        out["hint_message"] = f"Hint #{state['hints_used']}: '{w}' (#{r})"
        return out


engine = Engine()


class NewGameReq(BaseModel):
    diff: Literal[1, 2, 3] = 1
    secret: str | None = None


class GuessReq(BaseModel):
    game_id: str
    word: str


class GameIdReq(BaseModel):
    game_id: str


@app.get("/")
def root():
    return FileResponse(WEB_DIR / "index.html")


@app.post("/api/new-game")
def new_game(req: NewGameReq):
    try:
        return engine.create_game(diff=req.diff, secret=req.secret)
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err))


@app.post("/api/guess")
def make_guess(req: GuessReq):
    try:
        return engine.guess(req.game_id, req.word)
    except KeyError as err:
        raise HTTPException(status_code=404, detail=str(err))
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err))
    except LookupError as err:
        raise HTTPException(status_code=422, detail=str(err))


@app.post("/api/hint")
def make_hint(req: GameIdReq):
    try:
        return engine.hint(req.game_id)
    except KeyError as err:
        raise HTTPException(status_code=404, detail=str(err))


@app.post("/api/give-up")
def give_up(req: GameIdReq):
    try:
        state = engine.get_game(req.game_id)
        state["given_up"] = True
        return engine.serialize_state(state, reveal=True)
    except KeyError as err:
        raise HTTPException(status_code=404, detail=str(err))


if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")