#!/usr/bin/env python3
"""
xdna.py — XDNA (NPU) program-set integration for Loom packages

A Loom package can ship more than one program set. `program/` holds the GPU
kernels every existing preset compiles; `program-xdna/` holds the AIE2P rewrite
of the files a card redirects for its `*-xdna` presets. Loom rejects one entry as
both `kernel.def` and `pipeline.def<kernel>` and one artifact cannot mix
`amdgpu` and `amd.xdna.aie2p` roots, so the split is the only way to keep the
GPU presets untouched while the NPU port lands file by file.

Subcommands:

  card    Add (or check, or remove) the `<set>-xdna` program sets, `<variant>-xdna`
          variants and `<preset>-xdna` presets in a package's model.json.
          Redirects a library to `program-xdna/<file>` only when that file
          exists. Idempotent; never edits the GPU sets or presets.
  gate    Open a package through libloom_text_embed (the provider path) with a
          named preset and classify the census. The merge gate: a package is
          mergeable only when the probe prints `OPEN OK`.
  merge   Copy `program-xdna/` into a live package and add the card entries,
          only after the source package's census is OPEN OK. Dry run by default.
  status  Gate several packages and print one checklist table.

The probe keeps 1 MiB of Loom error where `gufo prompt` keeps 2048 bytes, so a
failing census names every kernel. Nothing here writes model weights: a package
is a card, programs and links to shipped parameters.
"""

import argparse
import copy
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEFAULT_SO = REPO / "build/release/loom/b/libloom_text_embed.so"
PROBE = REPO / "build/release/loom_open_probe"
PROBE_SOURCE = REPO / "tools/loom/open_probe.c"
EMBED_INCLUDE = REPO / "src/models/loom/embed"
XDNA_DIR = "program-xdna"

# The stages a package census can stop at, in compile order.
STAGES = [
    ("PARSE/", "front-end: parse"),
    ("SYMBOL/", "front-end: symbols"),
    ("STRUCTURE/", "front-end: structure"),
    ("NOT_FOUND", "front-end: resolution"),
    ("RESOURCE_EXHAUSTED", "parameter residency (pool budget)"),
    ("TARGET/", "target records"),
    ("LOWERING/", "command-program preparation"),
    ("UNIMPLEMENTED", "command schedule (portable topology)"),
    ("OUT_OF_RANGE", "encoding (16-bit references)"),
    ("XDNA/", "AIE2P realization"),
    ("BACKEND/", "AIE2P backend"),
]


def step(message):
    print(f"xdna: {message}", flush=True)


def fail(message):
    print(f"xdna: error: {message}", file=sys.stderr, flush=True)
    return 2


def read_card(package):
    card = Path(package) / "model.json"
    if not card.is_file():
        raise SystemExit(f"xdna: error: {card} is not a package card")
    return json.loads(card.read_text())


def write_card(package, card):
    path = Path(package) / "model.json"
    path.write_text(json.dumps(card, indent=2) + "\n")


def entry_path(entry):
    return entry if isinstance(entry, str) else entry.get("path")


def with_path(entry, path):
    return path if isinstance(entry, str) else {**entry, "path": path}


def redirect(entry, package, sets):
    """`program/rel` -> `program-xdna/rel` when the shadow file exists."""
    path = entry_path(entry)
    if not path or not path.startswith("program/"):
        return entry
    shadow = XDNA_DIR + "/" + path[len("program/"):]
    if (Path(package) / shadow).is_file():
        sets.add(shadow)
        return with_path(entry, shadow)
    return entry


def program_sets(card):
    return card.get("programs") or {}


def base_sets(card):
    return [name for name in program_sets(card) if not name.endswith("-xdna")]


def xdna_name(name):
    return name + "-xdna"


def build_card(package, card, note=True, sets_out=None):
    """Return `card` plus one `-xdna` set, variant and preset per existing set.

    The GPU sets, variants and presets are copied verbatim. A shadow set only
    differs where a `program-xdna/` file exists, so the set stays valid while
    the port lands file by file."""
    new = copy.deepcopy(card)
    programs = new.setdefault("programs", {})
    variants = new.setdefault("variants", {})
    presets = new.setdefault("presets", {})
    redirected = set()
    migrated = []
    for name in base_sets(card):
        source = card["programs"][name]
        shadow = copy.deepcopy(source)
        shadow["libraries"] = [
            redirect(entry, package, redirected)
            for entry in source.get("libraries", [])
        ]
        shadow["inputs"] = [
            redirect(entry, package, redirected)
            if isinstance(entry, dict)
            else entry
            for entry in source.get("inputs", [])
        ]
        programs[xdna_name(name)] = shadow
        migrated.append(name)
        # Variants and presets that select this set get an XDNA twin.
        for variant_name, variant in (card.get("variants") or {}).items():
            twin_name = xdna_name(variant_name)
            if variant_name.endswith("-xdna"):
                continue
            twin = copy.deepcopy(variant)
            for service_name, service in (twin.get("services") or {}).items():
                chosen = service.get("programs") or []
                if name in chosen:
                    service["programs"] = [
                        xdna_name(p) if p == name else p for p in chosen
                    ]
            if note:
                twin["description"] = (
                    "XDNA (NPU) program set: "
                    + (variant.get("description") or "").strip()
                ).strip()
            variants[twin_name] = twin
        for preset_name, preset in (card.get("presets") or {}).items():
            if preset_name.endswith("-xdna"):
                continue
            if preset.get("programs") != name:
                continue
            twin = copy.deepcopy(preset)
            twin["programs"] = xdna_name(name)
            if preset.get("variant"):
                twin["variant"] = xdna_name(preset["variant"])
            presets[xdna_name(preset_name)] = twin
    if sets_out is not None:
        sets_out.update(redirected)
    return new


def validate(package, card, shadow_files):
    """Problems that keep a card from opening, and readiness warnings."""
    package = Path(package)
    errors = []
    warnings = []
    programs = program_sets(card)
    for name, preset in (card.get("presets") or {}).items():
        variant = (card.get("variants") or {}).get(preset.get("variant"))
        if variant is None:
            errors.append(f"preset {name} names variant {preset.get('variant')!r}")
        elif preset.get("programs") not in (
            variant.get("services", {}).get(preset.get("service"), {})
            .get("programs", [])
        ):
            errors.append(
                f"preset {name} selects program set {preset.get('programs')!r}, "
                f"which its variant does not list"
            )
    for name, preset in (card.get("presets") or {}).items():
        if preset.get("programs") not in programs:
            errors.append(f"preset {name} names missing program set {preset.get('programs')!r}")
    for variant_name, variant in (card.get("variants") or {}).items():
        for service_name, service in (variant.get("services") or {}).items():
            for chosen in service.get("programs") or []:
                if chosen not in programs:
                    errors.append(
                        f"variant {variant_name}/{service_name} names missing program set {chosen!r}"
                    )
    for name, program_set in programs.items():
        for entry in program_set.get("libraries", []):
            path = entry_path(entry)
            if path and not (package / path).is_file():
                errors.append(f"program set {name} ships missing {path}")
        for entry in program_set.get("inputs", []):
            if not isinstance(entry, dict):
                path = entry
            else:
                path = entry.get("path")
                for data in entry.get("data", []):
                    if not (package / data).is_file():
                        errors.append(f"program set {name} reads missing {data}")
            if path and not (package / path).is_file():
                errors.append(f"program set {name} ships missing {path}")
    # Every file a shadow set redirects must exist and be reachable.
    for name, program_set in programs.items():
        for entry in program_set.get("libraries", []):
            path = entry_path(entry)
            if path and path.startswith(XDNA_DIR + "/") and not (package / path).is_file():
                errors.append(f"program set {name} redirects to missing {path}")
    for name in base_sets(card):
        for entry in programs[name].get("libraries", []):
            path = entry_path(entry)
            if path and path.startswith(XDNA_DIR + "/"):
                errors.append(f"GPU program set {name} redirects to {path}")
    unreferenced = set(shadow_files) - {
        entry_path(entry)
        for program_set in programs.values()
        for entry in program_set.get("libraries", [])
        + [
            e
            for e in program_set.get("inputs", [])
            if isinstance(e, dict)
        ]
    }
    for path in sorted(unreferenced):
        warnings.append(f"{path} is not referenced by any program set")
    return errors, warnings


def cmd_split(args):
    """Populate `program-xdna/` from a port tree that differs from the GPU tree."""
    package = Path(args.package)
    port = Path(args.port) / "program"
    gpu = Path(args.gpu) / "program"
    if not port.is_dir() or not gpu.is_dir():
        raise SystemExit(f"xdna: error: {port} and {gpu} must both be program trees")
    port_files = {str(path.relative_to(port)): path for path in port.rglob("*")
                  if path.is_file()}
    gpu_files = {str(path.relative_to(gpu)) for path in gpu.rglob("*")
                 if path.is_file()}
    shadow = package / XDNA_DIR
    changed = []
    for relative, path in sorted(port_files.items()):
        twin = gpu / relative
        if twin.is_file() and twin.read_bytes() == path.read_bytes():
            continue
        changed.append(relative)
        destination = shadow / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
    removed = sorted(gpu_files - set(port_files))
    pruned = []
    if args.prune and shadow.is_dir():
        for path in sorted(shadow.rglob("*")):
            relative = str(path.relative_to(shadow))
            if path.is_file() and relative not in changed:
                path.unlink()
                pruned.append(relative)
    print(json.dumps({
        "package": str(package),
        "port": str(port),
        "gpu": str(gpu),
        "copied": changed,
        "pruned": pruned,
        "only_in_gpu": removed,
    }, indent=2))
    for path in removed:
        print(f"xdna: warning: {path} exists only in the GPU tree", file=sys.stderr)
    step(f"{len(changed)} differing file(s) copied to {shadow}")
    if args.write_card:
        card = read_card(package)
        sets = set()
        write_card(package, build_card(package, card, note=not args.no_note,
                                       sets_out=sets))
        step(f"wrote {package}/model.json ({len(sets)} redirected file(s))")
    return 0


def cmd_card(args):
    package = Path(args.package)
    card = read_card(package)
    shadow_files = {
        str(path.relative_to(package))
        for path in (package / XDNA_DIR).rglob("*.loom")
    } if (package / XDNA_DIR).is_dir() else set()
    if args.remove:
        new = copy.deepcopy(card)
        for key in ("programs", "variants", "presets"):
            for name in list((card.get(key) or {})):
                if name.endswith("-xdna"):
                    del new[key][name]
        write_card(package, new)
        step(f"removed every -xdna entry from {package}/model.json")
        return 0
    sets = set()
    new = build_card(package, card, note=not args.no_note, sets_out=sets)
    if args.write:
        write_card(package, new)
        step(f"wrote {package}/model.json")
    errors, warnings = validate(package, new, shadow_files)
    print(json.dumps({
        "package": str(package),
        "xdna_sets": [n for n in (new.get("programs") or {}) if n.endswith("-xdna")],
        "xdna_presets": [n for n in (new.get("presets") or {}) if n.endswith("-xdna")],
        "shadow_files": len(shadow_files),
        "redirected": sorted(sets),
        "writable": bool(sets),
        "errors": errors,
        "warnings": warnings,
    }, indent=2))
    for warning in warnings:
        print(f"xdna: warning: {warning}", file=sys.stderr)
    if errors:
        for error in errors:
            print(f"xdna: error: {error}", file=sys.stderr)
        return 1
    if not sets and args.require_shadow:
        print("xdna: error: no program-xdna file is referenced: the XDNA preset "
              "still compiles the GPU programs and is not an NPU program set",
              file=sys.stderr)
        return 1
    return 0


def find_xrt(override):
    explicit = override or os.environ.get("GUFO_XRT_LIB")
    if explicit:
        candidate = Path(explicit) / "lib" / "libxrt_coreutil.so"
        if candidate.is_file():
            return candidate.parent
        candidate = Path(explicit)
        if (candidate / "libxrt_coreutil.so").is_file():
            return candidate
        raise SystemExit(f"xdna: error: no XRT library under {explicit}")
    for pattern in ("/nix/store/*xrt-amdxdna*/lib", "/opt/xilinx/xrt/lib"):
        for path in sorted(Path("/").glob(pattern.lstrip("/"))):
            if (path / "libxrt_coreutil.so").is_file():
                return path
    raise SystemExit(
        "xdna: error: no XRT library found; pass --xrt or set GUFO_XRT_LIB"
    )


def build_probe():
    PROBE.parent.mkdir(parents=True, exist_ok=True)
    command = [
        os.environ.get("CC", "cc"),
        "-O2",
        "-o",
        str(PROBE),
        str(PROBE_SOURCE),
        f"-I{EMBED_INCLUDE}",
        "-ldl",
    ]
    result = subprocess.run(command, text=True, capture_output=True)
    if result.returncode != 0:
        raise SystemExit("xdna: error: probe build failed:\n" + result.stderr)
    return PROBE


def classify(error_text):
    stages = [label for token, label in STAGES if token in error_text]
    return stages[0] if stages else ("clean" if not error_text else "unknown")


def census(error_text):
    loci = {}
    for match in re.finditer(
        r"([\w./-]+\.(?:loom|cxx)):(\d+):(\d+): ([\w]+/[\d]+): ([^;]+)", error_text
    ):
        path, line, column, code, message = match.groups()
        loci[(path, int(line), int(column), code)] = message.strip()
    codes = {}
    for (_, _, _, code) in loci:
        codes[code] = codes.get(code, 0) + 1
    topology = {}
    for match in re.finditer(
        r"UNIMPLEMENTED; source operation `([\w.]+)` is not representable", error_text
    ):
        topology[match.group(1)] = topology.get(match.group(1), 0) + 1
    return loci, codes, topology


def run_gate(args):
    package = Path(args.package).resolve()
    xrt = None if args.device == "null" else find_xrt(args.xrt)
    so = Path(args.so or DEFAULT_SO)
    if not so.is_file():
        raise SystemExit(f"xdna: error: no Loom library at {so}")
    probe = Path(args.probe or PROBE)
    if args.rebuild or not probe.is_file():
        step(f"building probe at {probe}")
        probe = build_probe()
    environment = dict(os.environ)
    if xrt is not None:
        environment["LD_LIBRARY_PATH"] = (
            str(xrt) + (":" + environment["LD_LIBRARY_PATH"]
                        if environment.get("LD_LIBRARY_PATH") else "")
        )
    command = [str(probe), str(so), args.device, str(package), args.preset,
               str(args.memory)]
    step("censusing "
         + " ".join(command[1:])
         + (f" (XRT {xrt})" if xrt else " (default device)"))
    started = time.time()
    result = subprocess.run(command, text=True, capture_output=True,
                            env=environment, timeout=args.timeout)
    elapsed = time.time() - started
    output = result.stdout + result.stderr
    if args.log:
        Path(args.log).parent.mkdir(parents=True, exist_ok=True)
        Path(args.log).write_text(output)
    clean = result.returncode == 0 and "OPEN OK" in output
    error_text = ""
    if not clean:
        marker = "error buffer: "
        index = output.find(marker)
        if index >= 0:
            error_text = output[index + len(marker):].strip()
        else:
            error_text = output.strip()
    loci, codes, topology = census(error_text)
    # Loom truncates its own error buffer (~37 parts, ~8 KiB): the printed
    # frontier is a sample, not a count.
    diagnostics = error_text.count("additional failure") + (1 if error_text else 0)
    truncated = len(error_text) >= 8000
    shadow_libraries = 0
    try:
        card = read_card(package)
        program_set = (card.get("presets") or {}).get(args.preset, {}).get("programs")
        for entry in (card.get("programs") or {}).get(program_set, {}).get("libraries", []):
            path = entry_path(entry) or ""
            if path.startswith(XDNA_DIR + "/"):
                shadow_libraries += 1
    except SystemExit:
        shadow_libraries = 0
    report = {
        "package": str(package),
        "preset": args.preset,
        "device": args.device,
        "clean": clean,
        "shadow_libraries": shadow_libraries,
        "returncode": result.returncode,
        "elapsed_seconds": round(elapsed, 1),
        "stage": classify(error_text),
        "loci": len(loci),
        "diagnostics": diagnostics,
        "truncated": truncated,
        "codes": codes,
        "topology": topology,
        "first_error": error_text.splitlines()[0][:400] if error_text else "",
        "log": str(args.log) if args.log else None,
    }
    print(json.dumps(report, indent=2))
    if loci:
        print(f"xdna: {len(loci)} unique failing location(s):")
        for (path, line, column, code), message in list(loci.items())[:args.max_loci]:
            print(f"  {path}:{line}:{column}: {code}: {message[:110]}")
        if len(loci) > args.max_loci:
            print(f"  ... {len(loci) - args.max_loci} more (see the log)")
    if truncated:
        print("xdna: note: Loom's error buffer is truncated (~8 KiB): this is a "
              "frontier sample, not a complete kernel count")
    if topology:
        print("xdna: command-schedule topology gaps: "
              + ", ".join(f"{op} x{count}" for op, count in topology.items()))
    if shadow_libraries == 0:
        print(f"xdna: warning: preset {args.preset} compiles no program-xdna file: "
              "it is the GPU program set and does not exercise an NPU port",
              file=sys.stderr)
    if clean:
        print(f"xdna: {package.name}: OPEN OK ({args.preset} on {args.device})")
        return 0
    print(f"xdna: {package.name}: NOT clean at stage '{report['stage']}' "
          f"({args.preset} on {args.device})")
    return 3


def fingerprint(package):
    """SHA-256 per file under a package's `program/`, for clobber checks."""
    import hashlib

    digests = {}
    root = Path(package) / "program"
    for path in sorted(root.rglob("*")):
        if path.is_file():
            digests[str(path.relative_to(root))] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
    return digests


def cmd_merge(args):
    source = Path(args.src).resolve()
    target = Path(args.dst).resolve()
    shadow = source / XDNA_DIR
    if not shadow.is_dir() or not any(shadow.rglob("*.loom")):
        raise SystemExit(f"xdna: error: {shadow} has no program source to merge")
    if not (target / "program").is_dir():
        raise SystemExit(f"xdna: error: {target}/program is missing")
    source_programs = fingerprint(source)
    target_programs = fingerprint(target)
    for relative, digest in sorted(source_programs.items()):
        landed = target_programs.get(relative)
        if landed is None:
            step(f"warning: {relative} exists only in the source package")
        elif landed != digest:
            return fail(
                f"{relative} differs between {source} and {target}: the live "
                "package has work this merge does not carry; reconcile by hand"
            )
    gate = run_gate(argparse.Namespace(
        package=source,
        preset=args.preset,
        device=args.device,
        so=args.so,
        xrt=args.xrt,
        probe=args.probe,
        rebuild=args.rebuild,
        memory=args.memory,
        timeout=args.timeout,
        log=args.log,
        max_loci=args.max_loci,
    ))
    if gate != 0:
        return fail("the source package's XDNA census is not OPEN OK; nothing merged")
    source_card = read_card(source)
    target_card = read_card(target)
    sets = set()
    generated = build_card(source, source_card, sets_out=sets)
    _, warnings = validate(source, generated, {
        str(path.relative_to(source)) for path in shadow.rglob("*.loom")
    })
    for warning in warnings:
        step(f"warning: {warning}")
    files = [path for path in shadow.rglob("*") if path.is_file()]
    step(f"{len(files)} program-xdna file(s), "
         f"{len([p for p in (source_card.get('presets') or {}) if p.endswith('-xdna')])} "
         "XDNA preset(s) from the source card")
    if not args.apply:
        print(json.dumps({
            "dry_run": True,
            "src": str(source),
            "dst": str(target),
            "files": [str(path.relative_to(source)) for path in files],
            "xdna_presets": sorted(
                name for name in (source_card.get("presets") or {})
                if name.endswith("-xdna")
            ),
        }, indent=2))
        step("dry run: pass --apply to copy program-xdna and add the card entries")
        return 0
    backup = target / f"model.json.pre-xdna-{time.strftime('%Y%m%d-%H%M%S')}"
    shutil.copy2(target / "model.json", backup)
    step(f"backup: {backup}")
    landed = []
    for path in files:
        relative = path.relative_to(source)
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        landed.append(str(relative))
    target_sets = set()
    target_card = build_card(target, read_card(target), sets_out=target_sets)
    write_card(target, target_card)
    step(f"copied {len(landed)} file(s); added "
         f"{len([n for n in target_card['programs'] if n.endswith('-xdna')])} "
         "program set(s) to the target card")
    # The merged package must still pass the same gate.
    merged_gate = run_gate(argparse.Namespace(
        package=target,
        preset=args.preset,
        device=args.device,
        so=args.so,
        xrt=args.xrt,
        probe=args.probe,
        rebuild=args.rebuild,
        memory=args.memory,
        timeout=args.timeout,
        log=args.log,
        max_loci=args.max_loci,
    ))
    if merged_gate != 0:
        shutil.copy2(backup, target / "model.json")
        return fail(
            "the merged package's census is not OPEN OK; the card was restored "
            f"from {backup.name} (copied program-xdna files stay, unreferenced)"
        )
    print(f"xdna: merged {source.name} -> {target}")
    print("xdna: next: run the GPU preset once "
          f"(GUFO_LOOM_PRESET={args.gpu_preset or '<GPU preset>'} "
          f"gufo prompt -m {target} ...) and only then serve.")
    return 0


def cmd_status(args):
    rows = []
    for spec in args.package:
        name, rest = spec.split("=", 1)
        path, preset = rest.rsplit(":", 1)
        namespace = argparse.Namespace(
            package=path,
            preset=preset,
            device=args.device,
            so=args.so,
            xrt=args.xrt,
            probe=args.probe,
            rebuild=args.rebuild,
            memory=args.memory,
            timeout=args.timeout,
            log=None,
            max_loci=args.max_loci,
        )
        card = read_card(path)
        shadow = len({
            p for p in (Path(path) / XDNA_DIR).rglob("*.loom")
        }) if (Path(path) / XDNA_DIR).is_dir() else 0
        gate = run_gate(namespace)
        rows.append({
            "package": name,
            "path": str(Path(path).resolve()),
            "preset": preset,
            "has_xdna_preset": preset in (card.get("presets") or {}),
            "shadow_files": shadow,
            "gate": "OPEN OK" if gate == 0 else "blocked",
        })
    print()
    print(f"{'package':10} {'census':9} {'shadow':6} {'preset':22} path")
    for row in rows:
        print(f"{row['package']:10} {row['gate']:9} "
              f"{row['shadow_files']:<6} {row['preset']:22} {row['path']}")
    return 0 if all(row["gate"] == "OPEN OK" for row in rows) else 3


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    subparsers = parser.add_subparsers(dest="command", required=True)

    card = subparsers.add_parser(
        "card", help="add, check or remove the XDNA program sets")
    card.add_argument("package")
    card.add_argument("--write", action="store_true",
                      help="write the generated card (default: report only)")
    card.add_argument("--remove", action="store_true",
                      help="remove every -xdna entry")
    card.add_argument("--no-note", action="store_true",
                      help="keep the variant descriptions unchanged")
    card.add_argument("--require-shadow", action="store_true",
                      help="fail when no program-xdna file is referenced")
    card.set_defaults(func=cmd_card)

    split = subparsers.add_parser(
        "split", help="populate program-xdna from a port tree")
    split.add_argument("package")
    split.add_argument("--port", required=True,
                       help="tree holding the XDNA program rewrite")
    split.add_argument("--gpu", required=True,
                       help="tree holding the untouched GPU programs")
    split.add_argument("--write-card", action="store_true")
    split.add_argument("--prune", action="store_true",
                       help="remove shadow files the port no longer differs on")
    split.add_argument("--no-note", action="store_true")
    split.set_defaults(func=cmd_split)

    def gate_arguments(sub):
        sub.add_argument("package")
        sub.add_argument("--preset", required=True)
        sub.add_argument("--device", default="xdna://0")
        sub.add_argument("--so", default=None)
        sub.add_argument("--xrt", default=None)
        sub.add_argument("--probe", default=None)
        sub.add_argument("--rebuild", action="store_true")
        sub.add_argument("--memory", type=int, default=0,
                         help="pool budget in MiB (0, the default, imposes "
                              "none: the gate is a compile census)")
        sub.add_argument("--timeout", type=float, default=3600)
        sub.add_argument("--log", default=None)
        sub.add_argument("--max-loci", type=int, default=20)

    gate = subparsers.add_parser(
        "gate", help="open a package's preset and classify the census")
    gate_arguments(gate)
    gate.set_defaults(func=lambda args: run_gate(args))

    merge = subparsers.add_parser(
        "merge", help="merge a clean XDNA program set into a live package")
    merge.add_argument("--src", required=True, help="staging package")
    merge.add_argument("--dst", required=True, help="live package")
    merge.add_argument("--preset", required=True, help="XDNA preset to gate")
    merge.add_argument("--gpu-preset", default=None,
                       help="GPU preset to verify after the merge")
    merge.add_argument("--device", default="xdna://0")
    merge.add_argument("--so", default=None)
    merge.add_argument("--xrt", default=None)
    merge.add_argument("--probe", default=None)
    merge.add_argument("--rebuild", action="store_true")
    merge.add_argument("--memory", type=int, default=0)
    merge.add_argument("--timeout", type=float, default=3600)
    merge.add_argument("--log", default=None)
    merge.add_argument("--max-loci", type=int, default=20)
    merge.add_argument("--apply", action="store_true")
    merge.set_defaults(func=cmd_merge)

    status = subparsers.add_parser(
        "status", help="gate several packages and print the checklist")
    status.add_argument("--package", action="append", required=True,
                        metavar="NAME=PATH:PRESET")
    status.add_argument("--device", default="xdna://0")
    status.add_argument("--so", default=None)
    status.add_argument("--xrt", default=None)
    status.add_argument("--probe", default=None)
    status.add_argument("--rebuild", action="store_true")
    status.add_argument("--memory", type=int, default=0)
    status.add_argument("--timeout", type=float, default=3600)
    status.add_argument("--max-loci", type=int, default=5)
    status.set_defaults(func=cmd_status)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
