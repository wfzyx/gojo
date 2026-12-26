#!/usr/bin/env python3
"""CI check: every specialized `serve` backend has vendor sampling defaults and host-logit wiring.

1. Parse each `case "<arch>"[, "<arch2>"]:` of the `serve` switch in src/main.odin.
2. Verify each arch has a `case` in vendor_sampling_defaults (src/core/sampler.odin).
3. Verify the backend's cmd_*_serve proc wires both `prefill_logits` and `decode_logits`.
Exit 0 on pass, 1 with one error line per problem otherwise.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAIN = ROOT / "src/main.odin"
SAMPLER = ROOT / "src/core/sampler.odin"
MODELS = ROOT / "src/models"


def block_after(text, start, open_ch="{", close_ch="}"):
    """Return the brace-balanced body starting at the first open_ch at/after `start`."""
    i = text.index(open_ch, start)
    depth = 0
    for j in range(i, len(text)):
        c = text[j]
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return text[i + 1 : j]
    raise ValueError("unbalanced braces")


def serve_cases(main_src):
    """Map arch -> cmd_*_serve proc from the specialized switch inside `case "serve":`."""
    m = re.search(r'case\s+"serve"\s*:', main_src)
    if not m:
        raise ValueError('no `case "serve":` in src/main.odin')
    body = main_src[m.end():]
    sw = re.search(r"switch\s+arch\s*\{", body)
    if not sw:
        raise ValueError("no `switch arch {` inside the serve case")
    sw_body = block_after(body, sw.start())
    out = {}
    for line in sw_body.splitlines():
        cm = re.match(r'\s*case\s+((?:"[^"]+"\s*,?\s*)+):\s*(.*)', line)
        if not cm:
            continue
        archs = re.findall(r'"([^"]+)"', cm.group(1))
        fn = re.search(r"models\.(cmd_\w+_serve)\b", cm.group(2))
        if not fn:
            continue  # `case:` fallbacks / non-backend arms
        for a in archs:
            out[a] = fn.group(1)
    return out


def sampler_archs(sampler_src):
    m = re.search(r"vendor_sampling_defaults\s*::\s*proc", sampler_src)
    if not m:
        raise ValueError("vendor_sampling_defaults not found in src/core/sampler.odin")
    body = block_after(sampler_src, m.start())
    archs = set()
    for cm in re.finditer(r'^\s*case\s+((?:"[^"]+"\s*,?\s*)+):', body, re.M):
        archs.update(re.findall(r'"([^"]+)"', cm.group(1)))
    return archs


def serve_proc_body(fn):
    for f in sorted(MODELS.glob("*.odin")):
        src = f.read_text()
        m = re.search(rf"^{fn}\s*::\s*proc", src, re.M)
        if m:
            return f, block_after(src, m.start())
    return None, None


def main():
    errors = []
    try:
        cases = serve_cases(MAIN.read_text())
        have = sampler_archs(SAMPLER.read_text())
    except (ValueError, OSError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    if not cases:
        errors.append("no specialized serve cases found in src/main.odin (parser out of date?)")
    for arch, fn in sorted(cases.items()):
        if arch not in have:
            errors.append(f'arch "{arch}": missing from vendor_sampling_defaults in src/core/sampler.odin')
        f, body = serve_proc_body(fn)
        if body is None:
            errors.append(f'arch "{arch}": {fn} not found under src/models/')
            continue
        for field in ("prefill_logits", "decode_logits"):
            if not re.search(rf"\b{field}\b", body):
                errors.append(f'arch "{arch}": {fn} ({f.relative_to(ROOT)}) does not wire {field}')
    if errors:
        for e in errors:
            print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print(f"ci_check_sampling: OK ({len(cases)} archs: {', '.join(sorted(cases))})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
