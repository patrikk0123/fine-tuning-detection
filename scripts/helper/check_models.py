import json

import cyclopts
import yaml
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.utils import disable_progress_bars

disable_progress_bars()
app = cyclopts.App(help=__doc__)

KIND_FILE = {"model": "config.json", "adapter": "adapter_config.json"}


def report(name: str, actual: str | None, expected: str) -> None:
    ok = actual == expected
    print(
        f"  {name:<8} {'ok' if ok else 'FAIL'} ({actual})"
        + ("" if ok else f" (yaml: {expected})")
    )


@app.command
def models(path: str = "data/models.yaml") -> None:
    entries = yaml.safe_load(open(path))["models"]
    arch_of = {m["repo"]: m["arch"] for m in entries}

    for m in entries:
        repo, rev, kind = m["repo"], m["revision"], m["kind"]
        print(repo)

        try:
            info = HfApi().model_info(repo, revision=rev)
        except Exception as e:
            report("revision", type(e).__name__, rev)
            continue

        report("revision", info.sha, rev)

        head = HfApi().model_info(repo).sha
        print(f"  {'latest':<8} {'yes' if head == rev else f'no, newer main {head}'}")

        files = {s.rfilename for s in info.siblings or []}
        has_file = KIND_FILE[kind] in files
        report("kind", kind if has_file else f"no {KIND_FILE[kind]}", kind)

        if "base" in m and "adapter_config.json" in files:
            cfg = json.load(
                open(hf_hub_download(repo, "adapter_config.json", revision=rev))
            )
            report("base", cfg.get("base_model_name_or_path"), m["base"])

        if kind == "adapter":
            arch = arch_of.get(m["base"], f"base {m['base']} not in yaml")
        elif has_file:
            arch = json.load(open(hf_hub_download(repo, "config.json", revision=rev)))[
                "model_type"
            ]
        else:
            arch = "no config.json"
        report("arch", arch, m["arch"])


@app.command
def ot(path: str = "data/models.yaml") -> None:
    data = yaml.safe_load(open(path))
    by_repo = {m["repo"]: m for m in data["models"]}

    for p in data["origin_tracer"]:
        child, base = p["child"], p["base"]
        print(f"{child} <- {base}")

        missing = [r for r in (child, base) if r not in by_repo]
        if missing:
            print(f"  FAIL not in models: {', '.join(missing)}")
            continue

        c = by_repo[child]
        report("arch", c["arch"], by_repo[base]["arch"])
        if c["kind"] == "adapter":
            report("base", c["base"], base)
            cfg = json.load(
                open(
                    hf_hub_download(
                        child, "adapter_config.json", revision=c["revision"]
                    )
                )
            )
            report("rank", str(cfg.get("r")), str(p.get("rank")))

        expect = p.get("expect", {})
        fast, full = expect.get("fast", "exact"), expect.get("full", "exact")
        print(f"  {'expect':<8} fast={fast} full={full}")

        if c["kind"] == "adapter":
            print(f"  {'targets':<8} {cfg.get('target_modules')}")

        print(f"  {'note':<8} {p.get('note')}")


@app.command
def mpt(path: str = "data/models.yaml") -> None:
    derived_pairs(path, "model_provenance")


@app.command
def ms(path: str = "data/models.yaml") -> None:
    derived_pairs(path, "model_similarity")


@app.command
def mpt_ms(path: str = "data/models.yaml") -> None:
    data = yaml.safe_load(open(path))
    mpt = {(p["child"], p["base"]): p for p in data["model_provenance"]}

    for p in data["model_similarity"]:
        q = mpt.get((p["child"], p["base"]))
        if q is None:
            print(f"{p['child']} <- {p['base']}: not in mpt")
            continue
        for k in p:
            if p[k] != q.get(k):
                print(f"{p['child']} <- {p['base']}: {k} ms={p[k]} mpt={q.get(k)}")


def derived_pairs(path: str, section: str) -> None:
    data = yaml.safe_load(open(path))
    by_repo = {m["repo"]: m for m in data["models"]}

    for p in data[section]:
        child, base = p["child"], p["base"]
        print(f"{child} <- {base}")

        missing = [r for r in (child, base) if r not in by_repo]
        if missing:
            print(f"  FAIL not in models: {', '.join(missing)}")
            continue

        c = by_repo[child]
        print(f"  {'derived':<8} {p['derived']}")
        print(f"  {'arch':<8} {c['arch']} <- {by_repo[base]['arch']}")

        if c["kind"] == "adapter":
            cfg = json.load(
                open(
                    hf_hub_download(
                        child, "adapter_config.json", revision=c["revision"]
                    )
                )
            )
            print(f"  {'parent':<8} {c['base']}")
            print(f"  {'rank':<8} {cfg.get('r')}")
            print(f"  {'targets':<8} {cfg.get('target_modules')}")
        else:
            card = HfApi().model_info(child, revision=c["revision"]).card_data
            print(f"  {'card':<8} {card.get('base_model') if card else None}")

        print(f"  {'note':<8} {p.get('note')}")


if __name__ == "__main__":
    app()
