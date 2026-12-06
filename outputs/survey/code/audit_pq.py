"""Recheck saved P/Q evidence. Standard library only. No torch imports or generated code execution."""
import csv
import json
from collections import Counter
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "literature"


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def save(name, rows):
    with (OUT/name).open("w", newline="", encoding="utf-8-sig") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def select(k):
    for folder in ("retry", "raw"):
        f = ROOT/folder/k/"status.json"
        if f.is_file() and (r := read(f))["state"] == "complete":
            return r, f
    raise ValueError(k)


def one(rows):
    elem, = rows
    return elem


def match(rows, pattern):
    pat = re.compile(pattern)
    return one((n, m) for n, s in enumerate(rows, 1) if (m := pat.search(s)))


def node_table(fx):
    return {m[1]: (i, s) for i, s in enumerate(fx, 1)
            if (m := re.match(r'^        (\w+)(?:: "[^"]*")? = ', s))}


def graph(case, ab, number):
    # B can also contain A/B recompilations for a different input layout.
    d = one((ROOT/"variants"/case/ab/"torchinductor").glob(f"model__{number}_inference_*"))
    return (str(d.relative_to(ROOT)), (d/"fx_graph_transformed.py").read_text().splitlines(),
            (d/"output_code.py").read_text().splitlines())


def inline_evidence(ir, weight, channels):
    """Propagate products of this particular weight through adds to a store."""
    idx = [i for i, s in enumerate(ir) if f"ops.load('{weight}'," in s]
    assert len(idx) in (1, channels)
    loads, products, reduced = set(), {}, set()
    for i in range(idx[0], len(ir)):
        s = ir[i].strip()
        m = re.match(r"(\w+) = ops\.(\w+)\((.*)\)", s)
        if not m:
            continue
        var, op, a = m.groups()
        args = a.split(", ")
        if i in idx:
            loads.add(var)
        elif op == "mul" and loads.intersection(args):
            products[var] = {var}
        elif op == "add":
            products[var] = set().union(*(products.get(x, set()) for x in args))
        elif op == "reduction" and args[-2] == "'sum'" and products.get(args[-1]):
            reduced.add(var)
        elif op.startswith("store"):
            if reduced:
                assert len(idx) == 1 and args[2] in reduced
                return idx[0]+1, i+1, "reduction"
            assert len(idx) == channels and len(products[args[2]]) == channels
            return idx[0]+1, i+1, "unrolled"
    raise ValueError(weight)


def unrolled_code(body, ptr, width):
    """Check generated Triton load-to-product-to-sum-to-store paths."""
    weights, terms = set(), {}
    for line in body.splitlines():
        s = line.strip()
        if f"tl.load({ptr} +" in s:
            weights.add(s.split()[0])
        elif (m := re.fullmatch(r"(tmp\d+) = (tmp\d+) ([+*]) (tmp\d+)", s)):
            dst, left, op, right = m.groups()
            if op == "*":
                terms[dst] = weights.intersection([left, right])
            else:
                terms[dst] = terms.get(left, set()) | terms.get(right, set())
        elif s.startswith("tl.store("):
            result = s.split(", ")[1]
            assert len(weights) == width and terms[result] == weights
            return
    raise ValueError(ptr)


def p_case(case, r, d, a, b, ac, bc, bdir):
    ir = (ROOT/bdir/"ir_pre_fusion.txt").read_text().splitlines()
    nodes = node_table(b)
    aa = [h for h in r["scan"]["hits"] if h["kind"] == "P"]
    assert d["names"] == r["sites"]["P"] and not d["compiles"][0]["events"]
    assert len(aa) == len(d["names"]) == len(set(d["names"]))
    assert sum("extern_kernels.convolution(" in s for s in ac) - sum(
        "extern_kernels.convolution(" in s for s in bc) == len(aa)
    for name, h, event in zip(d["names"], aa, d["compiles"][1]["events"], strict=True):
        n, prod = event["node"], event["product"]
        assert event["ir"] == event["after"] == "Pointwise"
        assert "self."+name.split(".")[-1]+"(" in event["source"]
        caller, patch = re.findall(r'/([^/"]+\.py)", line (\d+), in \w+', event["source"])[-2:]
        assert "channel_sum" in event["source"]
        bn, expr = nodes[n]
        assert f"aten.sum.dim_IntList({prod}, [-1])" in expr
        wview = re.search(r"aten.mul.Tensor\(\w+, (\w+)\)", nodes[prod][1])[1]
        w = re.search(r"aten.(?:view|reshape).default\((arg\w+),", nodes[wview][1])[1]
        assert w == h["detail"][0]["args"][1]
        an, stmt = node_table(a)[h["nodes"][0]]
        assert f", {w}," in stmt and "convolution.default" in stmt
        ai, _ = match(ac, rf"extern_kernels\.convolution\([^,]+, {w},")
        bi, call = match(bc, rf"(triton_\w+)\.run\((.*\b{w}\b.*)\)")
        kernel, args = call.groups()
        line, kdef = match(bc, rf"^def {kernel}\((.*)\):")
        ptr = kdef[1].split(", ")[args.split(", ").index(w)]
        body = "\n".join(bc[line:]).split("'''",1)[0]
        width = int(event["shape"][-1])
        start, end, form = inline_evidence(ir, w, width)
        assert (width < 8) == (form == "unrolled")
        assert "tl.store(" in body and " * " in body
        if form == "unrolled":
            assert body.count(f"tl.load({ptr} +") == width and "tl.sum(" not in body
            assert "triton_poi_" in kernel
            unrolled_code(body, ptr, width)
        else:
            assert "tl.sum(" in body and f"tl.load({ptr} +" in body
        yield [name, ":".join(caller), ":".join(patch), w, str(an), bn, n, width,
               form, f"{start}-{end}", str(ai), bi, kernel, line]


def q_case(r, d, a, b, ac, bc):
    pairs = r["sites"]["Q"]
    assert d["names"] == [name for p in pairs for name in p]
    assert not d["compiles"][0]["events"]
    assert [e["rule"] for e in d["compiles"][1]["events"]] == ["matmul_fuse_pattern_two"]*len(pairs)
    hits = [h for h in r["scan"]["hits"] if h["kind"] == "Q"]
    na, nb = node_table(a), node_table(b)
    merged = [(m[1], m[2]) for s in b if (m := re.search(
        r'(\w+): "f32\[64, 256\]" = torch.ops.aten.mm.default\(\w+, (\w+)\)', s))]
    for pair, hit, (mm, cat) in zip(pairs, hits, merged, strict=True):
        alines, acalls, biases = [], [], []
        for node, label in zip(hit["nodes"], ["query", "key"], strict=True):
            num, expr = na[node]
            assert f"self.{label}(" in next(x for x in reversed(a[:num]) if "# File:" in x)
            bias = re.search(r"aten.addmm.default\((\w+), (\w+),", expr)
            biases.append(bias[1])
            frozen = na[bias[1]][1].split("self.")[-1]
            acall, _ = match(ac, rf"extern_kernels.addmm\({frozen},")
            alines.append(str(num))
            acalls.append(str(acall))
        assert hit["detail"][0]["args"][1] == hit["detail"][1]["args"][1]
        num = nb[mm][0]
        assert f"split_with_sizes.default({mm}, [128, 128], 1)" in b[num]
        split = b[num].split(" =")[0].strip()
        for j, bias in enumerate(biases):
            item = one(s.split(":")[0].strip() for s in b[num:num+12] if f"= {split}[{1-j}]" in s)
            assert any(f"aten.add.Tensor({item}, {bias})" in s for s in b[num:num+20])
        frozen = nb[cat][1].split("self.")[-1]
        assert '"f32[128, 256]"' in nb[cat][1]
        bi, _ = match(bc, rf"extern_kernels.mm\(.*, {frozen}, out=")
        patch = next(x for x in b[num:num+10] if "in separate" in x)
        yield [" | ".join(pair), "modeling_mobilebert.py:201,202",
               re.search(r"models.py:\d+", patch)[0], frozen, ",".join(alines), num,
               mm, 128, "two_mm", "", ",".join(acalls), bi, "extern_kernels.mm", ""]


def main():
    rows, screens = [], []
    for p in csv.DictReader((ROOT/"env/panel.csv").read_text().splitlines()):
        k = p["id"]
        r, f = select(k)
        for t in "PQ":
            eager = len(r["sites"][t])
            eligible = eager if t == "P" or r["freeze"] else 0
            fx = r["scan"]["counts"][t]
            screens.append(dict(model=k, kind=t, eager=eager, eager_policy=eligible,
                                fx=fx, registered=r["counts"][t], status=str(f.relative_to(ROOT))))
            if k == "hf14" and t == "Q":
                fx_text = (f.parent/r["graph_file"]).read_text()
                print(k, "existing three-way splits", fx_text.count("[384, 384, 384], 1)"))
            if not r["counts"][t]:
                continue
            case = f"{k}-{t}"
            d = read(ROOT/"variants"/case/"result.json")
            adir, a, ac = graph(case, "A", 0)
            bdir, b, bc = graph(case, "B", 1)
            results = list(p_case(case, r, d, a, b, ac, bc, bdir) if t == "P"
                           else q_case(r, d, a, b, ac, bc))
            assert len(results) == d["registered"] == d["net_events"]
            for n, values in enumerate(results, 1):
                fields = ("module caller patch_at_capture weight A_fx_lines B_fx_line "
                          "B_node input_channels form B_ir_pre_lines A_code_lines B_code_line kernel B_def_line")
                rows.append(dict(case=case, ordinal=n, **dict(zip(fields.split(), values, strict=True)),
                                 A_dir=adir, B_dir=bdir))
    print(Counter(r["form"] for r in rows))
    print(Counter(r["caller"] for r in rows))
    for t in "PQ":
        print(t, {k: (sum(r[k]>0 for r in screens if r["kind"] == t),
                      sum(r[k] for r in screens if r["kind"] == t))
                  for k in ["eager", "eager_policy", "fx", "registered"]})
    save("pq-audit.csv", rows)
    save("pq-screens.csv", screens)


if __name__ == "__main__":
    main()
