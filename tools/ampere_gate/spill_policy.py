"""Policy over fully verified CUDA objects. The release trace uses raw SASS names."""

import json
import mmap
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASELINE_SHA256 = "381f7939c66f355bfbde9d7e63ee44a4bc5315b570a59b5ad77fda3004e29800"
UPSTREAM = "5a390ff9c9b4091b4dfa290328e0588fcdf18537"
BASELINE = ROOT / "downstream/gates/upstream-0243-sm86.json"
FLASH86 = ROOT / "downstream/gates/upstream-0243-flash-next-sm86.json"
FLASH86_SHA256 = "841aaea246d2f34fb4bcf80de8b66a52bcac36555de4a67588e7e4fdd625cae9"
AGNES86 = ROOT / "downstream/gates/upstream-0243-agnes-31-flash-sm86.json"
AGNES86_SHA256 = "0a459373a2ba0e7c12b8bcf05405bcbc04d682202cbd123216cc5fc2cfaa8177"
SM80 = ROOT / "downstream/gates/upstream-0243-sm80-audit.json"
SM80_SHA256 = "58fbc7467899863568e32c824224aa07a710e5cddc885023481ef0b38f0f7723"
VENDOR = ROOT / "downstream/gates/cublaslt-12.8.4.1-sm86.json"
VENDOR_SHA256 = "86cb224ea49bdd9aef880cd501ef6f4379646496939ce74d5ed0b46f3c0f27f0"


def verified_vendor(library):
    """Only exact names from the reviewed CUDA module inventory are eligible."""
    raw = VENDOR.read_bytes()
    if sha256(raw).hexdigest() != VENDOR_SHA256:
        raise ValueError("unreviewed vendor inventory")
    record = json.loads(raw)
    path = Path(library).resolve(strict=True)
    with path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as image:
        if sha256(image).hexdigest() != record["sha256"]:
            raise ValueError("wrong vendor library SHA-256")
        dynamic = subprocess.check_output(["readelf", "-d", path], text=True)
        if re.findall(r"\(SONAME\).*?\[([^]]+)\]", dynamic) != [record["soname"]]:
            raise ValueError("wrong vendor library SONAME")
        for name, proof in record["symbols"].items():
            offset = proof["offset"]
            if image[offset - 1 : offset + len(name) + 1] != b"\0" + name.encode("ascii") + b"\0":
                raise ValueError(f"vendor symbol missing at reviewed offset: {name}")
    return record


def source_root(tu):
    # A trace may be replayed from a different checkout. Hash the original
    # Ninja dependencies against the same pinned baseline as a local build.
    if Path(tu).resolve().is_relative_to(ROOT):
        return ROOT
    for line in Path("CMakeCache.txt").read_text().splitlines():
        if line.startswith("CMAKE_HOME_DIRECTORY:INTERNAL="):
            home = Path(line.split("=", 1)[1]).resolve()
            if home.name == "engine" and Path(tu).resolve().is_relative_to(home.parent):
                return home.parent
    raise ValueError(f"cannot locate project sources for {tu}")


def dependency_hash(obj, tu):
    root = source_root(tu)
    # Include transitive project headers. Local build outputs do not establish
    # ownership. The selected geometry source is itself a dep of its wrapper.
    lines = subprocess.check_output(["ninja", "-t", "deps", obj], text=True).splitlines()
    if not lines or not lines[0].endswith("(VALID)"):
        raise ValueError(f"missing or stale Ninja dependencies: {obj}")
    sources = set()
    for line in lines[1:]:
        if not line.strip():
            continue
        path = Path(line.strip()).resolve()
        if path.is_relative_to(root) and not path.is_relative_to(Path.cwd()):
            sources.add(path)
    if Path(tu).resolve() not in sources:
        raise ValueError(f"missing TU dependency: {tu}")
    digest = sha256()
    for path in sorted(sources):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        data = path.read_bytes()
        if sys.platform == "win32":
            data = data.replace(b"\r\n", b"\n")
        digest.update(sha256(data).digest())
    return digest.hexdigest()


def windows_signature(name):
    # Preserve all Itanium template arguments, substitutions and parameter types.
    # Only the checkout hash in nvcc's anonymous namespace varies by build root.
    if name.startswith("_Z"):
        return re.sub(r"(_GLOBAL__N__)[0-9a-f]{8}(?=_\d+_\w+_cu_[0-9a-f]{8})", r"\g<1>00000000", name)
    if name.startswith("?"):
        compiler = shutil.which("cl.exe")
        tool = shutil.which("undname.exe") or (compiler and Path(compiler).with_name("undname.exe"))
        if tool:
            try:
                output = subprocess.check_output([tool, name], text=True, stderr=subprocess.STDOUT)
                match = re.search(r'is :-? "(.*)"', output)
                if match:
                    return match[1]
            except (OSError, subprocess.CalledProcessError):
                pass
    return name


def identify(rows):
    # Keep the full signature, including template arguments. Never match prefixes.
    if not rows:
        return
    if sys.platform == "win32":
        names = [windows_signature(r["entry_function"]) for r in rows]
    else:
        names = subprocess.check_output(
            ["c++filt", "-n"],
            input="".join(r["entry_function"] + "\n" for r in rows),
            text=True,
        ).splitlines()
    if len(names) != len(rows):
        raise ValueError("incomplete symbol table")
    hashes = {}
    root = source_root(rows[0]["tu"])
    for row, name in zip(rows, names):
        obj = row["object"]
        if obj not in hashes:
            hashes[obj] = dependency_hash(obj, row["tu"])
        row["deps_sha256"] = hashes[obj]
        row["signature"] = name
        row["source"] = Path(row["tu"]).resolve().relative_to(root).as_posix()


def costs(row):
    return [row["spill_stores_bytes"], row["spill_loads_bytes"]]


def decide(rows, lock, sm="sm_86"):
    if lock["upstream"] != UPSTREAM or lock["sm"] != sm:
        raise ValueError("baseline revision or SM mismatch")
    seen = set()
    for r in rows:
        key = r["source"], r["signature"], r["sm"]
        if key in seen:
            raise ValueError(f"ambiguous spill identity {key}")
        seen.add(key)
        tu = lock["files"].get(r["source"])
        reason = "new"
        if r["sm"] == lock["sm"] and tu:
            old = tu["entries"].get(r["signature"])
            if tu["deps_sha256"] != r["deps_sha256"]:
                reason = "changed source or header"
            elif old is not None:
                reason = "upstream"
                r["baseline_bytes"] = old
                r["spill_delta_bytes"] = [a - b for a, b in zip(costs(r), old, strict=True)]
        r["policy"] = reason


def check_trace(entries, trace, products, required=None, *, vendor=None, reports=None):
    """Trace format binds each observed symbol to an actual linked product."""
    inventory = defaultdict(list)
    for row in entries:
        for product in row["products"]:
            inventory[product, row["sm"], row["entry_function"]].append(row)
    paths = {Path(p).name: Path(p) for p in products}
    if not trace["entries"] or not trace["profile"].strip():
        raise ValueError("empty active profile")
    used, owned, external = set(), set(), {}
    owned_launches = 0
    for launch in trace["entries"]:
        name = launch["binary"]
        if name not in used:
            if sha256(paths[name].read_bytes()).hexdigest() != trace["binary_sha256"][name]:
                raise ValueError(f"wrong binary for active profile: {name}")
            used.add(name)
        key = name, launch["sm"], launch["entry_function"]
        count = launch.get("launches", 1)
        if type(count) is not int or count <= 0:
            raise ValueError(f"invalid launch count for {key}")
        if key not in inventory:
            if (not vendor or key[:2] != (vendor["binary"], vendor["sm"])
                    or key[2] not in vendor["symbols"]):
                raise ValueError(f"unknown active entry {key}")
            item = external.setdefault(key, {
                "binary": name, "sm": key[1], "entry_function": key[2], "launches": 0,
                "soname": vendor["soname"], "sha256": vendor["sha256"], **vendor["symbols"][key[2]],
            })
            item["launches"] += count
            continue
        # Linked entries always take precedence, including collisions with vendor names.
        owned.add(key)
        owned_launches += count
        for row in inventory[key]:
            if any(costs(row)):
                raise ValueError(f"active kernel spills: {key}")
    if required is not None and required not in used:
        raise ValueError("missing candidate in active profile")
    if reports is not None:
        reports.append({
            "profile": trace["profile"],
            "binary_sha256": {name: trace["binary_sha256"][name] for name in sorted(used)},
            "owned_entries": len(owned), "owned_launches": owned_launches,
            "external_vendor": list(external.values()),
            "external_launches": sum(item["launches"] for item in external.values()),
        })
    return len(trace["entries"])


def sm86_reference(geometry):
    reference = BASELINE.read_bytes()
    if sha256(reference).hexdigest() != BASELINE_SHA256:
        raise ValueError("unreviewed change to frozen baseline")
    lock = json.loads(reference)
    if sys.platform == "win32" and geometry == "q4_lite":
        raw = (BASELINE.parent / "upstream-0243-windows-sm86.json").read_bytes()
        if sha256(raw).hexdigest() != "85cbc1a4753a44b48c90fb5ec169cdbfca2f1d0c517db392a5d2ed6c07ae6362":
            raise ValueError("unreviewed Windows baseline")
        windows = json.loads(raw)
        # A register allocation can vary between builds. Require the exact
        # pinned upstream signature, transitive inputs and costs for each alias.
        for source, tu in windows["files"].items():
            for name, signature in tu.get("upstream_sm86_aliases", {}).items():
                original = lock["files"][source]
                if (original["deps_sha256"] != tu["deps_sha256"]
                        or original["entries"][signature] != tu["entries"][name]):
                    raise ValueError("unverified Windows spill alias")
        return windows
    if geometry == "flash_next":
        raw = FLASH86.read_bytes()
        if sha256(raw).hexdigest() != FLASH86_SHA256:
            raise ValueError("unreviewed Flash-Next baseline")
        replacements = json.loads(raw)
        if (replacements["geometry"] != geometry or replacements["sm"] != "sm_86"
                or replacements["upstream"] != UPSTREAM or replacements["toolkit"] != lock["toolkit"]):
            raise ValueError("Flash-Next control mismatch")
        # Replace complete TU records. Never union the signatures of two shapes.
        lock["files"].update(replacements["files"])
        lock["geometry"] = geometry
    elif geometry == "agnes_31_flash":
        raw = AGNES86.read_bytes()
        if sha256(raw).hexdigest() != AGNES86_SHA256:
            raise ValueError("unreviewed Agnes-3.1-Flash baseline")
        replacements = json.loads(raw)
        if (replacements["geometry"] != geometry or replacements["sm"] != "sm_86"
                or replacements["upstream"] != UPSTREAM or replacements["toolkit"] != lock["toolkit"]):
            raise ValueError("Agnes-3.1-Flash control mismatch")
        # Agnes-3.1-Flash shares the exact MoE/hidden/head shape of q4_lite (only n_layers=48).
        # Every replaced upstream TU must match the frozen q4_lite spill entries verbatim.
        for source, tu in replacements["files"].items():
            original = lock["files"].get(source)
            if original is None or original["entries"] != tu["entries"]:
                raise ValueError(f"Agnes-3.1-Flash control adds or alters spill entries: {source}")
        lock["files"].update(replacements["files"])
        lock["geometry"] = geometry
    if lock["geometry"] != geometry:
        raise ValueError("no reference for this geometry")
    return lock


def apply(rows, products, active, geometry="q4_lite", *, vendor=None, reports=None):
    bad = [row for row in rows if any(costs(row))]
    identify(bad)
    decide([r for r in bad if r["sm"] != "sm_80"], sm86_reference(geometry))
    ampere80 = [r for r in bad if r["sm"] == "sm_80"]
    if ampere80:
        reference = SM80.read_bytes()
        if sha256(reference).hexdigest() != SM80_SHA256:
            raise ValueError("unreviewed change to frozen sm_80 baseline")
        decide(ampere80, json.loads(reference), "sm_80")
    for path in active:
        check_trace(rows, json.loads(Path(path).read_text()), products, vendor=vendor, reports=reports)
