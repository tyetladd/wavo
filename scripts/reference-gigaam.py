#!/usr/bin/env -S uv run --script
# Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "gigaam[torch] @ git+https://github.com/salute-developers/GigaAM@e9bbf2e773eedd217c6f0d3b89b9728c41332b7d",
#   "httpx>=0.28.1", "tqdm>=4.67.1", "whisper-normalizer>=0.1.15", "zhconv>=1.4.3",
# ]
# ///
"""Sber's own GigaAM code on wer.py's sets and the app's speech fixtures, as a reference.

    scripts/reference-gigaam.py run --models v4_rnnt,v4_ctc,v3_e2e_rnnt,v3_e2e_ctc
                                    --sets fleurs-ru,fleurs-en,fixtures
                                    [--fixtures DIR] [--limit N]

Writes each clip's text in wer.py's JSONL, to `.cache/wer/texts/reference/ref-<model>/<set>.jsonl`,
and continues where it stopped, so `wer.py`'s `score` and `rate` read them. Runs on the CPU; clips
over the package's 30 s go through its `transcribe_longform` (its own VAD) and are marked
`longform`. The dual-head models (v4) give their `e2e` text. Models download from Sber's CDN into
`.cache/gigaam/`, never `~/.cache`. `fixtures` is the app's `make fixtures` output: each `.wav`
with its `.txt` reference, the file's stem as id.
"""

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True  # importing wer.py leaves no __pycache__ in scripts/
spec = importlib.util.spec_from_file_location("wer", HERE / "wer.py")
wer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wer)

os.environ.setdefault("HF_HOME", str(wer.WORK / "hf"))
DOWNLOADS = wer.WORK.parent / "gigaam"
BACKEND = "reference"
KNOWN = ("v4_rnnt", "v4_ctc", "v3_e2e_rnnt", "v3_e2e_ctc", "v3_rnnt", "v3_ctc")
FIXTURES = Path.home() / "work" / "wavoscribe" / "target" / "fixtures"


def fixture_clips(folder: Path) -> list[tuple[str, Path, str]]:
    return [
        (wav.stem, wav, wav.with_suffix(".txt").read_text(encoding="utf-8").strip())
        for wav in sorted(folder.glob("*.wav"))
        if wav.with_suffix(".txt").exists()
    ]


def seconds(path: Path) -> float:
    """The clip's length as the model gets it: gigaam's own loader, 16 kHz mono."""
    import gigaam

    return gigaam.load_audio(str(path)).shape[-1] / 16000


def text_of(result) -> str:
    """The e2e head's text of a dual-head result, else the single head's."""
    if isinstance(result, dict):
        return result["e2e"].text
    return result.text


def longform_text(result) -> str:
    if isinstance(result, dict):
        result = result["e2e"]
    return " ".join(s.text.strip() for s in result.segments if s.text.strip())


def load(name: str):
    import gigaam
    import torch

    torch.set_num_threads(os.cpu_count() or 4)
    model = gigaam.load_model(name, fp16_encoder=False, device="cpu", download_root=str(DOWNLOADS))
    loaded = getattr(model.cfg, "model_name", None)
    if loaded != name:
        sys.exit(f"asked for {name}, the package loaded {loaded}")
    return model


def run(args):
    models = args.models.split(",")
    if bad := [m for m in models if m not in KNOWN]:
        sys.exit(f"unknown model {', '.join(bad)}: one of {', '.join(KNOWN)}")

    sets = args.sets.split(",")
    for name in models:
        model = load(name)
        for dataset in sets:
            clips = fixture_clips(args.fixtures) if dataset == "fixtures" else wer.clips(dataset)
            if args.limit:
                clips = clips[: args.limit]
            out = wer.texts_of(BACKEND, f"ref-{name}", dataset)
            out.parent.mkdir(parents=True, exist_ok=True)
            done = set()
            if out.exists():
                done = {json.loads(x)["id"] for x in out.read_text().splitlines()}
            todo = [c for c in clips if c[0] not in done]
            if not todo:
                continue
            text_of(model.transcribe(str(todo[0][1])))  # warm-up, out of the times
            long = 0
            with open(out, "a", encoding="utf-8") as f:
                for id, audio, _ in wer.tqdm(todo, desc=f"{name} {dataset}", **wer.CLIP_BAR):
                    audio_s = seconds(audio)
                    longform = audio_s > 30.0
                    start = time.perf_counter()
                    if longform:
                        text = longform_text(model.transcribe_longform(str(audio)))
                        long += 1
                    else:
                        text = text_of(model.transcribe(str(audio)))
                    time_s = time.perf_counter() - start
                    row = {"id": id, "text": text, "audio_s": round(audio_s, 3),
                           "time_s": round(time_s, 4), "longform": longform}  # fmt: skip
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
            print(f"{name} {dataset}: {len(todo)} clips, {long} longform", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--models", default="v4_rnnt,v4_ctc,v3_e2e_rnnt,v3_e2e_ctc")
    r.add_argument("--sets", default="fleurs-ru")
    r.add_argument("--fixtures", type=Path, default=FIXTURES)
    r.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
