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

    scripts/reference-gigaam.py score [--models ...]   # the Markdown table of what's run
    scripts/reference-gigaam.py dump --model v4_rnnt AUDIO... [--out DIR]   # per-layer outputs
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


def transcribe(model, audio: Path, audio_s: float) -> tuple[str, bool]:
    """The clip's text, and whether it went through the long-form path (over the package's 30 s)."""
    if audio_s > 30.0:
        return longform_text(model.transcribe_longform(str(audio))), True
    return text_of(model.transcribe(str(audio))), False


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
            lengths = {id: seconds(audio) for id, audio, _ in todo}
            shortest = min(todo, key=lambda c: lengths[c[0]])
            transcribe(model, shortest[1], lengths[shortest[0]])  # warm-up, out of the times
            long = 0
            with open(out, "a", encoding="utf-8") as f:
                for id, audio, _ in wer.tqdm(todo, desc=f"{name} {dataset}", **wer.CLIP_BAR):
                    audio_s = lengths[id]
                    start = time.perf_counter()
                    text, longform = transcribe(model, audio, audio_s)
                    long += longform
                    time_s = time.perf_counter() - start
                    row = {"id": id, "text": text, "audio_s": round(audio_s, 3),
                           "time_s": round(time_s, 4), "longform": longform}  # fmt: skip
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
            print(f"{name} {dataset}: {len(todo)} clips, {long} longform", flush=True)


# The fixtures read as plain speech, scored by WER: their references are written as said. ru-it and
# ru-terms are the dictionary's, written as spoken (`докер`), so their WER punishes a model that
# writes `Docker`: ru-it is scored by its terms instead ([term_hits]), ru-terms not at all.
RU_FIXTURES = ("ru-general", "ru-typical", "ru-long", "ru-short")


def rows_of(model: str, dataset: str) -> list[dict]:
    file = wer.texts_of(BACKEND, model, dataset)
    return [json.loads(x) for x in file.read_text().splitlines()] if file.exists() else []


def term_hits(app: Path):
    """The core's `the_it_dictionary_reads_its_page` count: of the terms the reading page writes
    (`docs/dictionary/it-ru-reading.md`, before its control paragraph), how many a text writes the
    same, each term found as a whole word, longest first so `Docker Compose` isn't also a `Docker`.
    Returns the count function and the page's total."""
    lines = (app / "core" / "dictionaries" / "it-ru.txt").read_text(encoding="utf-8").splitlines()
    terms = {l.rsplit("->", 1)[-1].strip() for l in lines if l.strip() and not l.startswith("#")}
    terms = sorted(terms, key=lambda t: (-len(t), t))
    page = (app / "docs" / "dictionary" / "it-ru-reading.md").read_text(encoding="utf-8")
    expected = page.split("---")[1].split("**Control")[0]

    def count(text: str) -> list[int]:
        found = []
        for term in terms:
            n, start = 0, 0
            while (i := text.find(term, start)) >= 0:
                end = i + len(term)
                if not (i and text[i - 1].isalnum()) and not (end < len(text) and text[end].isalnum()):
                    text = text[:i] + " " + text[end:]
                    n, start = n + 1, i + 1
                else:
                    start = end
            found.append(n)
        return found

    want = count(expected)
    return (lambda text: sum(min(g, w) for g, w in zip(count(text), want))), sum(want)


def score(args):
    """One line per model: FLEURS ru, its no-digits clips, the IT terms, the plain fixtures, speed."""
    hits, total = term_hits(args.fixtures.parents[1])
    head = ["model", "fleurs-ru", "no digits", "missing", f"IT terms (of {total})", *RU_FIXTURES]
    head += ["speed", "longform"]
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    refs = {id: text for id, _, text in fixture_clips(args.fixtures)}
    global BACKEND
    BACKEND = args.backend
    for model in args.models.split(","):
        names = (f"ref-{model}", f"ref-{model}+dict") if BACKEND == "reference" else (model, f"{model}+dict")
        for name in names:
            cells = [name]
            fleurs = rows_of(name, "fleurs-ru")
            if fleurs:
                (full, plain) = wer.score(name, "fleurs-ru", "ru", BACKEND)
                cells += [full["rate"], plain["rate"], full["missing"]]
            else:
                cells += ["", "", ""]
            fixtures = {r["id"]: r["text"] for r in rows_of(name, "fixtures")}
            cells.append(hits(fixtures["ru-it"]) if "ru-it" in fixtures else "")
            cells += [wer.rate([(refs[f], fixtures[f])], "ru") if f in fixtures else "" for f in RU_FIXTURES]
            timed = fleurs or rows_of(name, "fixtures")
            audio, spent = sum(r["audio_s"] for r in timed), sum(r["time_s"] for r in timed)
            cells += [f"{audio / spent:.1f}x" if spent else "", sum(r.get("longform", False) for r in timed)]
            if len(timed):
                print("| " + " | ".join(str(c) for c in cells) + " |")


def dump(args):
    """Every stage's output for each AUDIO, as raw f32 with shapes.json, for wavo's per-layer tests."""
    import numpy as np
    import torch

    model = load(args.model)
    enc = model.encoder
    seen: dict[str, np.ndarray] = {}

    def keep(name, value):
        seen[name] = value.detach().float().cpu().numpy()[0]

    hooks = [enc.encoder_embed.register_forward_hook(lambda m, i, o: keep("embed", o[0]))]
    index = 0
    for k, stack in enumerate(enc.encoder.encoders):
        hooks.append(stack.register_forward_hook(lambda m, i, o, k=k: keep(f"stack{k}", o)))
        for layer in stack.layers:
            hooks.append(layer.register_forward_hook(lambda m, i, o, n=index: keep(f"layer.{n}", o)))
            index += 1

    head = model.heads["e2e"]
    for audio in args.audio:
        seen.clear()
        with torch.inference_mode():
            wav, length = model.prepare_wav(str(audio))
            features, flen = model.preprocessor(wav, length)
            keep("mel", features.transpose(1, 2))
            encoded, _ = enc(features, flen)
            keep("encoded", encoded.transpose(1, 2))
            if hasattr(head, "decoder_layers"):  # CTC: the logits before log_softmax
                keep("head", head.decoder_layers(encoded).transpose(1, 2))
            else:  # RNN-T: the joint's encoder projection
                keep("head", head.joint.enc(encoded.transpose(1, 2)))
            text = text_of(model.transcribe(str(audio)))
        for k in range(len(enc.encoder.encoders)):  # each stack's output back at 40 ms, 768 wide
            seen[f"stack{k}"] = seen[f"stack{k}"].reshape(-1, seen["embed"].shape[-1])
        out = args.out / Path(audio).stem
        out.mkdir(parents=True, exist_ok=True)
        for name, value in seen.items():
            value.astype("<f4").tofile(out / f"{name}.f32")
        shapes = {name: list(value.shape) for name, value in seen.items()}
        (out / "shapes.json").write_text(json.dumps(shapes, indent=1))
        (out / "text.txt").write_text(text, encoding="utf-8")
        print(f"{out}: mel {shapes['mel']}, embed {shapes['embed']}, {index} layers, {text[:60]}")
    for h in hooks:
        h.remove()


def import_bench(args):
    """wavoscribe's `core/examples/bench` lines (`<file>\t<took ms>\t<audio ms>\t<text>`) as
    wer.py texts, under `texts_of(args.backend, args.name, args.set)`, to score with the reference."""
    out = wer.texts_of(args.backend, args.name, args.set)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = 0
    with open(out, "w", encoding="utf-8") as f:
        for line in args.tsv.read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            if line.startswith("#") or len(parts) < 3:
                continue
            took, audio = float(parts[1]) / 1000, float(parts[2]) / 1000
            text = parts[3] if len(parts) > 3 else ""
            file = Path(parts[0])
            id = file.stem if args.set == "fixtures" else file.name  # as fixture_clips and wer.clips name them
            row = {"id": id, "text": text, "audio_s": audio, "time_s": took}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            rows += 1
    print(f"{out}: {rows} rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--models", default="v4_rnnt,v4_ctc,v3_e2e_rnnt,v3_e2e_ctc")
    r.add_argument("--sets", default="fleurs-ru")
    r.add_argument("--fixtures", type=Path, default=FIXTURES)
    r.add_argument("--limit", type=int, default=0)
    c = sub.add_parser("score")
    c.add_argument("--models", default="v4_rnnt,v4_ctc,v3_e2e_rnnt,v3_e2e_ctc")
    c.add_argument("--fixtures", type=Path, default=FIXTURES)
    c.add_argument("--backend", default="reference")
    i = sub.add_parser("import-bench")
    i.add_argument("--tsv", type=Path, required=True)
    i.add_argument("--name", required=True)
    i.add_argument("--set", default="fleurs-ru")
    i.add_argument("--backend", default="wavo-cpu")
    d = sub.add_parser("dump")
    d.add_argument("--model", default="v4_rnnt")
    d.add_argument("--out", type=Path, default=wer.WORK.parent / "zap")
    d.add_argument("audio", type=Path, nargs="+")
    args = parser.parse_args()
    {"run": run, "score": score, "dump": dump, "import-bench": import_bench}[args.command](args)


if __name__ == "__main__":
    main()
