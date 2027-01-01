# SPDX-License-Identifier: MIT
"""Check the sm86 CLI on a resident checkpoint. Run with one visible GPU.

python3 check_graph_logits.py BINARY MODEL_DIR [--one-moe] [--mtp-unit PATH_TO_NC86_UNIT]
--one-moe needs ~10 GiB of scratch space (~12 GiB with --mtp-unit).
The regression fixture keeps the embedding, all 40 mixers, dense layers,
first routed layer and full BF16 head so a 24 GiB GPU can replay graphs.
--mtp-unit also keeps the draft weights and checks score_mtp at depth three.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np


def one_moe(src, dest, keep_mtp=False):
    dest.mkdir()
    (dest / "tekken.json").symlink_to((src / "tekken.json").resolve())
    cfg = json.loads((src / "params.json").read_text())
    pattern = cfg["hybrid_layer_pattern"]
    first = pattern.index("E")
    keep = [i for i, kind in enumerate(pattern) if kind != "E" or i == first]
    cfg["hybrid_layer_pattern"] = "".join(pattern[i] for i in keep)
    cfg["n_layers"] = len(keep)
    share = cfg["dsa"]["sharing"].split(",")
    cfg["dsa"]["sharing"] = ",".join(share[i] for i in keep)
    (dest / "params.json").write_text(json.dumps(cfg))
    for shard in sorted(src.glob("*.safetensors")):
        with shard.open("rb") as inp:
            header = json.loads(inp.read(int.from_bytes(inp.read(8), "little")))
            base = inp.tell()
            entries, reads, offset = {}, [], 0
            for name, spec in header.items():
                if name.startswith("layers."):
                    _, index, rest = name.split(".", 2)
                    i = int(index)
                    if i not in keep or (i != first - 1 and pattern[i] in "M*" and
                                         not rest.startswith("attention")):
                        continue
                    name = f"layers.{keep.index(i)}.{rest}"
                elif name not in ("tok_embeddings.weight", "output.weight", "norm.weight",
                                  "wide_residual_readout.read_logit") and not (
                                      keep_mtp and name.startswith("mtp_")):
                    continue
                lo, hi = spec["data_offsets"]
                reads.append((base + lo, hi - lo))
                spec["data_offsets"] = [offset, offset + hi - lo]
                offset += hi - lo
                entries[name] = spec
            if not entries:
                continue
            h = json.dumps(entries).encode()
            h += b" " * (-len(h) % 8)
            with (dest / shard.name).open("wb") as out:
                out.write(len(h).to_bytes(8, "little"))
                out.write(h)
                for start, n in reads:
                    inp.seek(start)
                    while n:
                        data = inp.read(min(n, 1 << 24))
                        if not data:
                            raise EOFError(shard)
                        out.write(data)
                        n -= len(data)


def check(binary, model, root):
    common = [binary, "--model", model, "--gpus", "1", "--ctx", "512", "--chunk", "32",
              "--mtp", "0", "--stable", "--fast-head", "1", "--cpu-threads", "6",
              "--placement", "split", "--split-fast"]
    for case, opts in [
        ("kld", ["--kld-eval", "4"]),
        ("sample", ["--temp", "0.7", "--top-p", "0.8", "--top-k", "20", "--min-p", "0"]),
        ("greedy", ["--temp", "0"]),
    ]:
        if case != "kld":
            opts += ["--ids", "1,112,451,802", "--gen", "5", "--seed", "42"]
        results = []
        for graphs in (False, True):
            dump = root / f"{case}-{graphs}"
            cmd = common + opts + ["--dump-taps", dump] + (["--graphs"] if graphs else [])
            run = subprocess.run(cmd, stderr=subprocess.PIPE, stdout=subprocess.DEVNULL)
            launches = sum(map(int, re.findall(rb"graph slot \d+ launches (\d+)", run.stderr)))
            if run.returncode or launches != ((3 if case == "kld" else 4) if graphs else 0):
                raise RuntimeError(f"{case}: unexpected graph count or failure\n{run.stderr.decode()}")
            if case == "kld":
                rows = np.fromfile(dump / "kld_logits.bin", "<f4").reshape(4, 262144)
                if not np.isfinite(rows).all() or (rows[1:] == rows[:-1]).all(axis=1).any():
                    raise AssertionError("non-finite or repeated logit row")
                results.append(rows.view("u4"))
            else:
                ids = list(map(int, (dump / "generated_ids.txt").read_text().split()))
                if len(ids) != 5:
                    raise AssertionError(ids)
                results.append(ids)
        np.testing.assert_array_equal(*results)
        print(case, "bitwise equal", results[0].size if case == "kld" else results[0],
              "graph launches", launches, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--one-moe", action="store_true")
    parser.add_argument("--mtp-unit", type=Path, help="also check score_mtp with nc86_unit")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        model = args.model
        if args.one_moe:
            model = root / "model"
            one_moe(args.model, model, keep_mtp=args.mtp_unit is not None)
        if args.mtp_unit:
            subprocess.run([args.mtp_unit.resolve(), "--score-mtp-graphs", model], check=True)
        check(args.binary.resolve(), model, root)
