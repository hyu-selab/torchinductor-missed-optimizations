"""Reconstruct the checkpoint study from FX text, event records, and timing blocks.

This audit does not import the original detector, experiment runner, or statistics
code. It never imports or executes any code from the archived graphs.
"""
import ast
import csv
import json
import math
import re
import statistics as st
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

DATA = Path("outputs/survey")
OUT = Path("build/extended")
REFERENCE = Path("results/expected/extended.json")


def require(condition, context):
    if not condition:
        raise ValueError(f"Evidence mismatch: {context}")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def stream(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(name, data):
    fields = list(dict.fromkeys(field for row in data for field in row))
    with (OUT / (name + ".csv")).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(data)


def index(data, keys):
    result = {}
    for row in data:
        key = tuple(str(row[k]) for k in keys.split())
        require(key not in result, f"Duplicate key {key}")
        result[key] = row
    return result


def compare(name, data, keys):
    """Compare by key, preserving blanks for unavailable measurements."""
    write(name, data)
    expected = index(rows(DATA / "summary" / (name + ".csv")), keys)
    actual = index(data, keys)
    require(actual.keys() == expected.keys(), (name, actual.keys() ^ expected.keys()))
    for key, row in actual.items():
        reference = expected[key]
        for column in row.keys() | reference.keys():
            value = row.get(column)
            old = reference.get(column, "")
            if isinstance(value, float):
                same = old != "" and math.isclose(value, float(old), rel_tol=1e-9, abs_tol=1e-8)
            else:
                same = ("" if value is None else str(value)) == old
            require(same, (name, key, column, "computed", value, "archived", old))
    print(f"  {name}: {len(data)} rows match")


# Only direct assignments to torch.ops calls are part of the original detector.
LINE = re.compile(r'^\s*(\w+)(?:: "([^"]*)")? = (torch\.ops\.[\w.]+)\((.*?)\)(?:;|\s*$)')
INTEREST = {"addmm.default", "add.Tensor", "reshape.default", "view.default", "convolution.default"}


def scan(path, record):
    """Rebuild the three node sets without trusting stored hit counts."""
    op, shape, args = {}, {}, {}
    siblings = defaultdict(list)
    for line in path.read_text().splitlines():
        match = LINE.match(line)
        if not match:
            continue
        n, dtype, fn, text = match.groups()
        op[n] = fn.removeprefix("torch.ops.aten.")
        dims = re.fullmatch(r"f32\[([0-9, ]+)\]", dtype or "")
        shape[n] = tuple(map(int, dims[1].split(","))) if dims else ()
        if op[n] in INTEREST:
            call = ast.parse("f(" + text + ")", mode="eval").body
            args[n] = [ast.unparse(x) for x in call.args]
            if op[n] == "addmm.default" and len(shape[n]) == 2 and len(args[n]) >= 3:
                siblings[args[n][1]].append(n)
    found = []
    for nodes in siblings.values():
        if len(nodes) == 2 and args[nodes[0]][2] != args[nodes[1]][2]:
            found.append(("Q", *nodes))
    for n, inputs in args.items():
        if op[n] == "add.Tensor":
            for v in inputs[:2]:
                if op.get(v) in ("reshape.default", "view.default") and len(shape[v]) >= 3:
                    mm = args[v][0]
                    if op.get(mm) == "mm.default":
                        found.append(("V", mm, v, n))
        if op[n] == "convolution.default" and len(inputs) >= 9:
            spatial = [shape.get(x, ()) for x in (inputs[0], n)]
            if (all(len(s) == 4 and s[2:] == (1, 1) for s in spatial)
                    and inputs[3:7] == ["[1, 1]", "[0, 0]", "[1, 1]", "False"]
                    and inputs[8] == "1"):
                found.append(("P", n))
    counts = {k: sum(hit[0] == k for hit in found) for k in "QPV"}
    require(counts == record["counts"], (path, counts, record["counts"]))
    require(dict(Counter(op.values())) == record.get("ops", record.get("op_counts")), path)
    if "hits" in record:
        archived = [(item["kind"], *item["nodes"]) for item in record["hits"]]
        require(sorted(found) == sorted(archived), f"{path} node identities")
    return counts, Counter(op.values())


def select(model, training=False):
    order = ("train-retry", "train") if training else ("retry", "raw")
    for directory in order:
        path = DATA / directory / model / ("result.json" if training else "status.json")
        if path.exists() and (r := read(path))["state"] == "complete":
            return path, r
    raise ValueError(f"Missing completed record for {model}")


def inline_sums(fx):
    # Count adjacent product and reduction in the scheduler IR.
    text = (fx.parent / "ir_pre_fusion.txt").read_text()
    pattern = r"= ops\.mul\([^)]*\)\s+reduction = ops\.reduction\(torch.float32, torch.float32, 'sum', mul\)"
    return len(re.findall(pattern, text))


def passes(values):
    require(values, "empty output comparison")
    return all(x["dtype"] == "torch.float32" and math.prod(x["shape"]) == x["n"]
               and x["nonfinite"] == 0 and x["outside"] == 0 for x in values)


def investigate():
    """Return one baseline per model and one case per eligible model and pattern."""
    base, cases, correctness, changes, codegen = [], [], [], [], []
    for spec in rows(DATA / "env/panel.csv"):
        model = spec["id"]
        path, r = select(model)
        require(all(str(r[k]) == spec[k] for k in spec), path)
        require(r["executed"] and r["graphs"] > 0, path)
        count, _ = scan(path.parent / r["graph_file"], r["scan"])
        raw_q = count["Q"]
        if not r["freeze"]:
            count["Q"] = 0
        require(count == r["counts"], f"{path} freezing filter")
        base.append(dict(**spec, input=r["input"], parameters=r["params"], graphs=r["graphs"],
                         first_s=r["first_s"], kernels=r["kernels"],
                         baseline_outside=sum(x["outside"] for x in r["baseline"]),
                         baseline_nonfinite=sum(x["nonfinite"] for x in r["baseline"]),
                         eager_P=len(r["sites"]["P"]), eager_Q=len(r["sites"]["Q"]),
                         raw_Q=raw_q, **count, occurrences=sum(count.values()),
                         cases=sum(n > 0 for n in count.values()), file=path.relative_to(DATA)))
        require(passes(r["baseline"]) == (base[-1]["baseline_outside"] == 0
                                         and base[-1]["baseline_nonfinite"] == 0), path)
        for pattern, n in count.items():
            if n == 0:
                continue
            key = f"{model}-{pattern}"
            folder = DATA / "variants" / key
            v = read(folder / "result.json")
            require((model, pattern, n) == (v["model"], v["kind"], v["registered"]), key)
            case = dict(case=key, id=model, kind=pattern, extension=model in {"hf02", "hf10"},
                        instances=n, modules=len(v["names"]), events=0, correct=None,
                        stage=1, primary="unmeasured", family="unmeasured")
            cases.append(case)
            if not v["names"]:
                require(v["state"] == "unmapped" and not v["compiles"] and not v["checks"], key)
                continue
            require(v["state"] == "complete", key)
            signatures, operations, events = [], [], []
            for comp in v["compiles"]:
                label = comp["label"]
                fx = min((folder / label).rglob("fx_graph_transformed.py"))
                signatures_arm, operations_arm = scan(fx, comp)
                operations.append(operations_arm)
                signatures.append(signatures_arm[pattern])
                events.append(len(comp["events"]))
                code = (fx.parent / "output_code.py").read_text()
                codegen.append(dict(case=key, arm=label, trigger=events[-1],
                                    signature=signatures[-1], generated=comp["generated"],
                                    extern_conv=code.count("extern_kernels.convolution("),
                                    extern_mm=code.count("extern_kernels.mm("),
                                    extern_addmm=code.count("extern_kernels.addmm("),
                                    inline_sum=inline_sums(fx), first_and_trace_s=comp["elapsed"],
                                    graph=fx.relative_to(DATA)))
            a, b = operations
            for name in sorted(a.keys() | b.keys()):
                if a[name] != b[name]:
                    changes.append(dict(case=key, op=name, A=a[name], B=b[name], diff=b[name]-a[name]))
            require([c["label"] for c in v["compiles"]] == ["A", "B"], key)
            delta = events[1] - events[0]
            extra = delta > 0 and signatures[1] < signatures[0]
            if pattern == "P":
                extra = extra and all(e["ir"] == "Pointwise" for e in v["compiles"][1]["events"])
            test_pairs = {(seed, p) for seed in (0, 7, 37) for p in ("Ae-Be", "Ae-Ac", "Ae-Bc", "Ac-Bc")}
            require(Counter((c["seed"], c["pair"]) for c in v["checks"]) == Counter(test_pairs), key)
            valid = all(passes(c["outputs"]) for c in v["checks"])
            require((delta, extra, valid) == (v["net_events"], v["l3"], v["correct"]), key)
            for c in v["checks"]:
                for j, measurement in enumerate(c["outputs"]):
                    correctness.append(dict(case=key, pair=c["pair"], seed=c["seed"],
                                            output=j, **measurement))
            case.update(events=delta, correct=valid, stage=2 if not extra else 3 + int(valid))
    compare("baseline", base, "id")
    compare("correctness", correctness, "case pair seed output")
    compare("fx_changes", changes, "case op")
    compare("codegen", codegen, "case arm")
    return base, cases


@lru_cache(None)
def student_critical(family):
    # Inverse CDF for four degrees of freedom. Solve 3u-u^3 = 2(1-.05/m)
    # with u = 2*sin(theta) and t = 2u/sqrt(1-u^2).
    u = 2 * math.sin(math.asin(1 - 0.05 / family) / 3)
    return 2 * u / math.sqrt(1 - u * u)


def interval(values, family=1):
    require(len(values) == 5, "Expected five process estimates")
    center = st.fmean(values)
    half = student_critical(family) * math.sqrt(st.variance(values) / len(values))
    return center, center - half, center + half


def summary(values, prefix):
    center, lo, hi = interval(values)
    return {prefix + "_" + k: v for k, v in dict(
        mean=center, median=st.median(values), var=st.variance(values), lo=lo, hi=hi).items()}


def effect(before, after, family=1):
    logs = [math.log(b) - math.log(a) for a, b in zip(before, after, strict=True)]
    mu, lo, hi = interval(logs, family)
    return tuple(-100 * math.expm1(x) for x in (mu, hi, lo))


def verdict(main, placebo, repeat):
    threshold = max(abs(repeat[0]), 1)
    if main[0] > threshold and main[1] > 0 and (not placebo or placebo[1] > 0):
        return "reduction"
    if main[0] < -threshold and main[2] < 0 and (not placebo or placebo[2] < 0):
        return "increase"
    return "inconclusive"


def intervention(v):
    def differences(a, b):
        return [x-y for x, y in zip(a, b, strict=True)]
    on = differences(v["A"], v["B"])
    off = differences(v["Aoff"], v["Boff"])
    return {**summary(on, "delta_us"), **summary(off, "off_delta_us"),
            **summary(differences(on, off), "did_us")}


def verify_run(folder):
    require((folder / "done").is_file(), f"Incomplete process in {folder}")
    env, = stream(folder / "env.jsonl")
    compiled = stream(folder / "compile.jsonl")
    checks = stream(folder / "verify.jsonl")
    require([r["label"] for r in compiled] == env["order"], folder)
    require(all(r["graphs"] == 1 for r in compiled), folder)
    require(Counter((r["label"], r["kind"]) for r in checks) ==
            Counter((arm, kind) for arm in env["order"] for kind in ["eagerA", "replay"]), folder)
    require(all(passes(c["values"]) for c in checks), folder)
    return env, compiled, checks


def timing(cases):
    dated = [c for c in cases if c["stage"] == 4]
    measured = {p.name for p in (DATA / "timing").iterdir() if p.is_dir()}
    require(measured == {c["case"] for c in dated}, "Timing eligibility")
    all_blocks, trials, processes, timings, rates, first = [], [], [], [], [], []
    for case in dated:
        key = case["case"]
        costs, rps = defaultdict(list), defaultdict(list)
        latencies = defaultdict(lambda: defaultdict(list))
        seconds, counts = Counter(), Counter()
        for rep in range(1, 6):
            folder = DATA / "timing" / key / str(rep)
            env, compiled, checks = verify_run(folder)
            require((folder / "whole.done").is_file() and rep == env["rep"] and
                    key == env["model"] + "-" + env["kind"], folder)
            site = stream(folder / "site.jsonl") if (folder / "site.jsonl").exists() else []
            for r in compiled:
                costs[r["label"]].append(r["seconds"])
            for r in site:
                costs["local_" + r["arm"]].append(r["seconds"])
            readings = stream(folder / "times.jsonl")
            trials.append(dict(case=key, rep=rep, gpu=env["gpu"], pid=env["pid"],
                               started=env["time"], compile=len(compiled), site=len(site),
                               verify=len(checks), blocks=len(readings),
                               calls=sum(r["n"] for r in readings), done=True))
            all_blocks.extend(readings)
            blocks = defaultdict(list)
            for r in readings:
                mode, arm = r["mode"], r["arm"]
                require(r["n"] == {"local": 32, "ordinary": 6, "replay": 6, "request": 3}[mode], folder)
                if mode == "request":
                    blocks[mode, arm].append(r["wall_us"])
                    counts[arm] += r["n"]
                    seconds[arm] += r["n"] * r["wall_us"] / 1e6
                else:
                    blocks[mode, arm].append(r["event_us"])
                    blocks[mode + "_wall", arm].append(r["wall_us"])
            for (mode, arm), data in blocks.items():
                expected = 6 if mode.startswith("local") else 3 * (len(env["order"]) + 1)
                require(len(data) == expected and min(data) > 0, (folder, mode, arm))
                latencies[mode][arm].append(st.median(data))
                if mode == "request":
                    rps[arm].append(1e6 / st.fmean(data))
                processes.append(dict(case=key, rep=rep, gpu=env["gpu"], mode=mode, arm=arm,
                                      blocks=len(data), median_us=st.median(data),
                                      mean_us=st.fmean(data), sample_var=st.variance(data)))
        for arm, times in costs.items():
            first.append(dict(case=key, arm=arm, **summary(times, "first_s")))
        require(counts["A"] == counts["B"], key)
        rates.append(dict(case=key, n_per_arm=counts["A"], A_rps=counts["A"]/seconds["A"],
                          B_rps=counts["B"]/seconds["B"], gain_pct=100*(seconds["A"]/seconds["B"]-1),
                          **summary(rps["A"], "A"), **summary(rps["B"], "B"),
                          **summary([100*(b/a-1) for a, b in zip(rps["A"], rps["B"])], "paired_gain_pct")))
        for mode, v in latencies.items():
            row = dict(case=key, mode=mode, gpu=env["gpu"])
            for arm, data in v.items():
                row.update(summary(data, arm))
            for prefix, mult in [("", 1), ("family_", 2 * len(dated))]:
                main = effect(v["A"], v["B"], mult)
                placebo = effect(v["P"], v["B"], mult) if "P" in v else ()
                repeat = effect(v["A"], v["AA"], mult)
                for field, values in [("reduction", main), ("placebo", placebo), ("noise", repeat)]:
                    for suffix, val in zip(["pct", "lo", "hi"], values):
                        row[prefix + field + "_" + suffix] = val
                row[prefix + "result"] = verdict(main, placebo, repeat)
            if "Aoff" in v:
                row.update(intervention(v))
            timings.append(row)
            if mode == "request":
                case.update(primary=row["result"], family=row["family_result"],
                            stage=4 + int(row["result"] == "reduction"))
    workload = []
    for mode in sorted({b["mode"] for b in all_blocks}):
        batch = [b for b in all_blocks if b["mode"] == mode]
        workload.append(dict(mode=mode, blocks=len(batch), calls=sum(b["n"] for b in batch),
                             host_seconds=math.fsum(b["n"]*b["wall_us"] for b in batch)/1e6))
    compare("blocks", workload, "mode")
    compare("trials", trials, "case rep")
    compare("initial", first, "case arm")
    compare("process", processes, "case rep mode arm")
    compare("times", timings, "case mode")
    compare("throughput", rates, "case")
    compare("cases", cases, "case")
    return [row for row in timings if row["mode"] == "request"]


def controls():
    tests, local, photos, estimates = [], [], [], []
    extra = DATA / "extra"
    for path in sorted(extra.glob("*/result.json")):
        key, r = path.parent.name, read(path)
        if key.startswith("photos-"):
            for pair, test in r["checks"].items():
                photos.append(dict(model=r["model"], pair=pair, input=r["shape"],
                                   B_events=len(r["compiles"]["B"]["events"]),
                                   argmax_changes=test["decisions"], **test["values"][0]))
        elif key.startswith("local-"):
            local.append(dict(rep=key.split("-")[-1], name=r["name"],
                              A=st.median(x["A"] for x in r["times"]),
                              B=st.median(x["B"] for x in r["times"]),
                              hits=len(r["events"]["B"]), outside=r["check"][0]["outside"]))
        elif key.startswith("dropout"):
            for pair, result in r["comparison"].items():
                tests.append(dict(test=key, pair=pair, **{k: x["outside"] for k, x in result.items()}))
        else:
            a, b = r["arms"].values()
            for pair, result in r["comparison"].items():
                tests.append(dict(test=key, pair=pair, input=r["input"],
                                  outside=sum(x["outside"] for x in result),
                                  nonfinite=sum(x["nonfinite"] for x in result),
                                  max_abs=max(x["max_abs"] for x in result), mm_A=a["mm"],
                                  mm_B=b["mm"], addmm_A=a["addmm"], addmm_B=b["addmm"],
                                  B_events=len(b["events"]), B_forced=sum(
                                      e.get("after") == "ComputedBuffer" for e in b["events"])))
    compare("photos", photos, "model pair")
    compare("extra_checks", tests, "test pair")
    compare("extra_local", local, "rep")
    point, low, high = effect([x["A"] for x in local], [x["B"] for x in local])
    estimates.append(dict(test="proj_w", mode="local", reduction=point, lo=low, hi=high))
    for group in ["t5", "b1"]:
        per_rep = []
        by_mode = defaultdict(lambda: defaultdict(list))
        for rep in range(1, 6):
            folder = extra / group / str(rep)
            verify_run(folder)
            blocks = defaultdict(list)
            for r in stream(folder / "times.jsonl"):
                mode = r["mode"]
                if mode != "local":
                    blocks[mode, r["arm"]].append(r["wall_us" if mode == "request" else "event_us"])
            for mode in ["request", "replay", "ordinary"]:
                row = dict(rep=rep, mode=mode)
                for arm in ["A", "B", "AA", "P", "Aoff", "Boff"]:
                    row[arm] = st.median(blocks[mode, arm])
                    by_mode[mode][arm].append(row[arm])
                per_rep.append(row)
        compare("extra_" + group, per_rep, "rep mode")
        for mode, v in by_mode.items():
            main, placebo, repeat = effect(v["A"], v["B"]), effect(v["P"], v["B"]), effect(v["A"], v["AA"])
            estimates.append(dict(test=group, mode=mode, reduction=main[0], lo=main[1], hi=main[2],
                                  A_us=st.fmean(v["A"]), B_us=st.fmean(v["B"]), placebo=placebo[0],
                                  placebo_lo=placebo[1], placebo_hi=placebo[2], noise=repeat[0],
                                  result=verdict(main, placebo, repeat), **intervention(v)))
    compare("extra_effects", estimates, "test mode")


def training():
    records, outcomes = [], []
    for model in sorted(p.name for p in (DATA / "train").iterdir() if p.is_dir()):
        path, r = select(model, training=True)
        for arm, run in r["arms"].items():
            for filename, fx in run["fx"].items():
                src = path.parent / arm / filename
                counts, _ = scan(src, fx)
                records.append(dict(id=model, arm=arm,
                                    direction="backward" if "backward" in filename else "forward",
                                    **counts, inline_sum=inline_sums(src), step_s=run["elapsed_s"],
                                    loss=run["loss"], grads=run["n_grad"], finite=run["grad_finite"],
                                    log=src.relative_to(DATA)))
        for pair, test in r["comparisons"].items():
            outcomes.append(dict(id=model, pair=pair, **{k: x["outside"] for k, x in test.items()}))
    compare("training", records, "id arm direction")
    write("training_errors", outcomes)


def coverage(base, cases, requests):
    """Recompute each denominator from its own experimental unit."""
    def n_models(selected):
        return len({item["id"] for item in selected})

    stages = []
    for group in ("all", "planned_rewrites", "Q", "P", "V"):
        for level in range(6):
            subset = [c for c in cases if c["stage"] >= level and (
                group == "all" or group == c["kind"] or
                (group == "planned_rewrites" and (level < 2 or not c["extension"])))]
            stages.append(dict(cohort=group, level=level, models=n_models(subset), cases=len(subset),
                               initial_occurrences=sum(c["instances"] for c in subset),
                               net_events_in_cases=sum(c["events"] for c in subset)))
    compare("funnel", stages, "cohort level")
    positive = [c for c in cases if c["stage"] >= 3]
    valid = [c for c in positive if c["correct"]]
    architecture = {}
    for kind in sorted({r["kind"] for r in base}):
        selected = [r for r in base if r["kind"] == kind]
        architecture[kind] = [len(selected), sum(r["occurrences"] > 0 for r in selected)]
    result = dict(
        checkpoints=len(base),
        compiled=sum(r["graphs"] > 0 for r in base),
        executed=sum(bool(read(DATA / r["file"])["executed"]) for r in base),
        baseline_pass=sum(r["baseline_outside"] == r["baseline_nonfinite"] == 0 for r in base),
        detected=n_models(cases),
        no_candidates=sum(r["occurrences"] == 0 for r in base),
        cases=len(cases),
        occurrences=sum(r["occurrences"] for r in base),
        net_events=sum(c["events"] for c in cases),
        additional_models=n_models(positive), additional_cases=len(positive),
        validated_models=n_models(valid), validated_cases=len(valid),
        request_reduction_models=n_models(c for c in valid if c["primary"] == "reduction"),
        simultaneous_reduction_models=n_models(c for c in valid if c["family"] == "reduction"))
    libraries = Counter(r["lib"] for r in base)
    expected = read(REFERENCE)
    summary_rows = []
    for label, value in result.items():
        old = expected["reported"][label]
        summary_rows.append(dict(metric=label, reported=old, recomputed=value, difference=value-old,
                                 status="VERIFIED" if value == old else "MISMATCH"))
    write("findings", summary_rows)
    write("architectures", [dict(architecture=k, total=v[0], detected=v[1]) for k, v in architecture.items()])
    write("requests", requests)
    for k, v in {"reported": result, "architectures": architecture, "libraries": dict(libraries)}.items():
        require(v.keys() == expected[k].keys(), (k, v.keys() ^ expected[k].keys()))
        for item, recounted in v.items():
            require(recounted == expected[k][item], (k, item, recounted, expected[k][item]))
    print(f"  Headline counts: {result}")
    print(f"  Architectures [total, detected]: {architecture}")


def report_rows(base, cases):
    """Link the inference rows to the corresponding model and case evidence."""
    inferred = {(r["ID"], r["pattern"][0] if r["occurrences"] != "0" else ""): r
                for r in rows(DATA / "summary/models.csv") if r["mode"] == "inference"}
    checked = []
    for r in base:
        model = r["id"]
        variants = [c for c in cases if c["id"] == model]
        for case in variants or [None]:
            key = (model, case["kind"] if case else "")
            old = inferred.pop(key)
            require(old["model"] == r["name"] and old["architecture"] == r["kind"]
                    and old["compilation"] == old["execution"] == "success"
                    and old["input"] == str(r["input"])
                    and int(old["baseline_outside"]) == r["baseline_outside"], key)
            if case:
                stage = case["stage"]
                require(old["stage"] == f"L{stage}" and int(old["occurrences"]) == case["instances"]
                        and old["validation"] == {None: "untested", False: "fail", True: "pass"}[case["correct"]]
                        and old["request_verdict"] == case["primary"]
                        and (old["simultaneous_verdict"] or "unmeasured") == case["family"]
                        and int(old["net_events"] or 0) == case["events"], key)
                reason = {1: "unmapped", 2: "no additional optimization",
                          3: "output validation failed"}.get(stage, case["primary"])
                require(bool(old["reason"]) == (stage < 5), key)
            else:
                reason = "baseline validation failed" if r["baseline_outside"] else "no candidate"
                require(old["stage"] == "N/A" and int(old["occurrences"]) == 0, key)
            checked.append(dict(id=model, name=r["name"], pattern=key[1], status=reason,
                                baseline_file=r["file"],
                                variant_file=f"variants/{case['case']}/result.json" if case else "",
                                timing_dir=f"timing/{case['case']}" if case and case["stage"] >= 4 else ""))
    require(not inferred, inferred.keys())
    write("model_evidence", checked)


def monitor():
    activity = defaultdict(list)
    for sample in stream(DATA / "env/monitor.jsonl"):
        running = defaultdict(set)
        for app in sample["apps"]:
            gpu, pid, *_ = app.split(", ")
            running[gpu].add(pid)
        for device in sample["gpu"]:
            i, gpu, clock, _, _, memory, *_ = device.split(", ")
            for pid in running[gpu]:
                activity[i, pid].append((int(clock), int(memory), running[gpu] - {pid}))
    observed = []
    for row in rows(OUT / "trials.csv"):
        points = activity[row["gpu"], row["pid"]]
        if points:
            clocks, memory, other = zip(*points)
            observed.append(dict(case=row["case"], rep=row["rep"], gpu=row["gpu"], pid=row["pid"],
                                 samples=len(points), min_clock=min(clocks), max_clock=max(clocks),
                                 peak_sampled_MiB=max(memory), other_pid=",".join(sorted(set.union(*other)))))
    compare("monitor", observed, "case rep")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("Independent reconstruction of the checkpoint study")
    base, cases = investigate()
    requests = timing(cases)
    monitor()
    controls()
    training()
    report_rows(base, cases)
    coverage(base, cases, requests)
    print(f"Independent reconstruction passed. Recomputed tables are in {OUT}.")


if __name__ == "__main__":
    main()
