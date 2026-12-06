"""Read-only V audit. Run python3 audit_v.py, or use --emit > new.csv.

Only the archived static FP32 inference dumps are supported. No Torch imports
or execution of graph text. Within these pairs the RHS weight names are unique
and stable. This is not a general cross-graph identity proof. Module names are
inferred by traversal order, not obtained from handler callbacks. Rank is a
proxy for bias vs residual in this manually reviewed panel only. Neither a
legal rewrite nor a runtime improvement follows from a signature match.
"""
import argparse
import csv
import io
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
HEADER = ("id sequence type target_inferred_by_order A_graph mm_source add_source "
          "A_mm_line A_view_line A_add_line A_mm A_view A_add common_weight A_other "
          "A_other_shape A_view_shape B_graph B_source B_line B_node B_op B_other "
          "B_other_shape").split()
CALL = re.compile(r'^\s*(\w+)(?:: "[^"]+")? = torch\.ops\.aten\.([\w.]+)\(([^)]*)\)')


def require(ok, context):
    if not ok:
        raise ValueError(context)


def graph(folder):
    files = list(folder.rglob("fx_graph_transformed.py"))
    require(len(files) == 1, (folder, len(files)))
    return files[0]


def parse(path):
    text = path.read_text(encoding="utf-8")
    shapes = dict(re.findall(r'(\w+): "f32\[([\d, ]+)\]"', text))
    nodes, hits, source = {}, [], ""
    for line, raw in enumerate(text.splitlines(), 1):
        if raw.strip().startswith("# File:"):
            source = raw.strip()[8:].split(" in ")[0].split("/")[-1]
        m = CALL.match(raw)
        if not m:
            continue
        name, op, args = m.groups()
        args = args.split(", ")
        nodes[name] = (op, args, source, line)
        if op != "add.Tensor":
            continue
        for side, view in enumerate(args[:2]):
            if view not in nodes or shapes.get(view, "").count(",") < 2:
                continue
            if nodes[view][0] not in ("reshape.default", "view.default"):
                continue
            mm = nodes[view][1][0]
            if mm in nodes and nodes[mm][0] == "mm.default":
                hits.append((mm, view, name, args[1-side], nodes[mm][1][1]))
    return shapes, nodes, hits


def changed_sites(path):
    shapes, nodes, hits = parse(path)
    require(not hits, (path, "residual V matches", hits))
    sites = {}
    for name, (op, args, source, line) in nodes.items():
        if not source.startswith(("models.py:", "<residual_")):
            continue
        if op == "addmm.default":
            weight, other = args[2], args[0]
        elif op == "add.Tensor" and nodes.get(args[0], (None,))[0] == "mm.default":
            weight, other = nodes[args[0]][1][1], args[1]
        else:
            continue
        require(weight not in sites, (path, "repeated B weight", weight))
        sites[weight] = [path.relative_to(ROOT).as_posix(), source, line, name,
                         op, other, shapes[other]]
    return sites


def external_calls(path):
    return path.with_name("output_code.py").read_text(encoding="utf-8").count(
        "extern_kernels.addmm(")


def audit(key):
    base = ROOT / "retry" / key
    if not (base / "status.json").is_file():
        base = ROOT / "raw" / key
    status = json.loads((base / "status.json").read_text())
    require(status["state"] == "complete", (key, status["state"]))
    raw = graph(base)
    raw_hits = parse(raw)[2]
    require(len(raw_hits) == status["counts"]["V"], (key, "raw V count"))
    if not raw_hits:
        return []
    folder = ROOT / "variants" / (key + "-V")
    result = json.loads((folder / "result.json").read_text())
    names = result["names"]
    a = graph(folder / "A") if names else raw
    shapes, nodes, hits = parse(a)
    require(len(hits) == result["registered"] == len(raw_hits), (key, "A count"))
    require(len({x[2] for x in hits}) == len(hits), (key, "duplicate add"))
    if names:
        b = graph(folder / "B")
        sites = changed_sites(b)
        require(len(sites) == len(hits) and set(sites) == {x[4] for x in hits},
                (key, "ambiguous or missing weight match"))
        fused = sum(v[4] == "addmm.default" for v in sites.values())
        ca, cb = result["compiles"]
        require(fused == len(cb["events"]) - len(ca["events"]) == result["net_events"]
                == external_calls(b) - external_calls(a), (key, "handler/code mismatch"))
    else:
        require(result["state"] == "unmapped", (key, "missing source mapping"))
    rows = []
    for i, (mm, view, add, other, weight) in enumerate(hits):
        kind = "bias" if "," not in shapes[other] else "residual"
        target, post = "", [""] * 7
        if names:
            target = names[i // 2 if key == "hf10" else i]  # two adds per Llama layer
            post = sites[weight]
            if kind == "bias":
                require(post[-2:] == [other, shapes[other]], (key, i, "bias changed"))
            else:
                require(post[-1] == shapes[mm], (key, i, "residual shape"))
        rows.append([key, i+1, kind, target, a.relative_to(ROOT).as_posix(),
                     nodes[mm][2], nodes[add][2], nodes[mm][3], nodes[view][3],
                     nodes[add][3], mm, view, add, weight, other, shapes[other],
                     shapes[view], *post])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit", action="store_true", help="write regenerated CSV to stdout")
    args = parser.parse_args()
    with (ROOT / "env/panel.csv").open(encoding="utf-8-sig", newline="") as stream:
        keys = sorted(row["id"] for row in csv.DictReader(stream))
    require(len(set(keys)) == len(keys), "unexpected panel")
    rows = [row for key in keys for row in audit(key)]
    require(bool(rows), "empty V audit")
    out = io.StringIO(newline="")
    csv.writer(out).writerows([HEADER, *rows])
    data = out.getvalue().encode("utf-8-sig")
    if args.emit:
        sys.stdout.buffer.write(data)
    else:
        require(data == (ROOT / "literature/v-audit.csv").read_bytes(),
                "CSV differs. Use --emit and diff to inspect.")
        print(f"Verified {len(keys)} checkpoints, {len(rows)} V sites,",
              sum(bool(r[17]) for r in rows), "paired,",
              sum(r[21] == "addmm.default" for r in rows), "new addmm.")


if __name__ == "__main__":
    main()
