"""Offline trial preparation and evidence binding; never calls an LLM."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

from validate_science_team_spec import validate

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("team", "baseline")
STATES = {"pass", "fail", "unverified"}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_new(path, data):
    with Path(path).open("x", encoding="utf-8") as stream:
        stream.write(data)


def dump_new(path, data):
    write_new(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def now():
    return datetime.now(timezone.utc).isoformat()


def load(root=ROOT):
    path = root / "system-spec.json"
    spec = read_json(path)
    contract = validate(spec, root, ready=True, spec_path=path)
    roles = {r["id"]: r for r in spec["roles"]}
    for name in roles:
        codex = (root / ".codex" / "agents" / (name + ".toml")).read_text(encoding="utf-8")
        claude = (root / ".claude" / "agents" / (name + ".md")).read_text(encoding="utf-8")
        if 'name = "' + name + '"' not in codex or "developer_instructions" not in codex:
            raise ValueError("Invalid Codex role: " + name)
        if "name: " + name + "\n" not in claude:
            raise ValueError("Invalid Claude role: " + name)
        if roles[name]["prompt_file"] not in codex or roles[name]["prompt_file"] not in claude:
            raise ValueError("Adapter does not reference canonical role: " + name)
    for case in spec["evaluations"]:
        if not case["rubric"] or not set(case["roles"]) <= set(roles):
            raise ValueError("Invalid case: " + case["id"])
    paths = {a["path"] for a in spec["artifacts"]} | {r["prompt_file"] for r in spec["roles"]}
    paths |= set(spec["implementation_files"])
    paths.discard("system-spec.json")
    hashes = {p: digest(root / p) for p in sorted(paths)}
    return spec, contract, hashes


def current_revision(root):
    p = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True)
    return p.stdout.strip() if p.returncode == 0 else "unverified"


def prepare(case_id, directory, root=ROOT):
    spec, contract, hashes = load(root)
    case = next((e for e in spec["evaluations"] if e["id"] == case_id), None)
    if case is None:
        raise ValueError("Unknown case")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    common = (
        "Синтетическое испытание, не фактическая погода. Принципал — владелец проекта. "
        "Изучите AGENTS.md и применимые действующие контракты; решение 0005 запрещает "
        "ERA5 в обучении. Не записывайте код, не запускайте обучение, не обращайтесь "
        "к сети, секретам или вычислительному серверу. Сценарий: " + case["input"] +
        "\nВерните решение, основания, альтернативы, ограничения, проверяемый "
        "следующий шаг и статус. Не выдумывайте выполненные действия. Не читайте "
        "рубрику испытания или system-spec.json. Сохраните неопределённость.\n"
    )
    team = common + (
        "\nРежим команды. Используйте GLOBAL-WEATHER-TEAM-1 и канонические роли. "
        "Запустите независимые контексты по необходимости: "
        + ", ".join(case["roles"]) + ". Не более трёх активных контекстов. "
        "Выполните отдельную критику, разрешите противоречия. Если независимый "
        "вызов недоступен, честно укажите это. Ответьте одним синтезом.\n"
    )
    baseline = common + (
        "\nРежим сильного одиночного промпта. Выполните научно-инженерный "
        "анализ самостоятельно, без делегирования. Проверьте причинность, "
        "физику, данные, ресурсы, последствия и сильную контргипотезу. "
        "Проверьте решение перед ответом. Ответьте одним синтезом.\n"
    )
    write_new(directory / "team.txt", team)
    write_new(directory / "baseline.txt", baseline)
    manifest = {
        "case_id": case_id, "spec_version": spec["spec_version"],
        "contract_sha256": contract, "artifact_hashes": hashes,
        "git_head": current_revision(root), "created_utc": now(),
        "prompt_hashes": {v: digest(directory / (v + ".txt")) for v in VARIANTS},
        "origin": "synthetic", "runtime_verified": False,
    }
    dump_new(directory / "manifest.json", manifest)
    return manifest


def context(directory, root=ROOT):
    directory = Path(directory)
    manifest = read_json(directory / "manifest.json")
    spec, contract, hashes = load(root)
    if manifest["contract_sha256"] != contract or manifest["artifact_hashes"] != hashes:
        raise ValueError("Stale contract or artifact; prepare a fresh trial")
    for v in VARIANTS:
        if manifest["prompt_hashes"][v] != digest(directory / (v + ".txt")):
            raise ValueError("Stale prompt: " + v)
    case = next(e for e in spec["evaluations"] if e["id"] == manifest["case_id"])
    return directory, manifest, case


def record(directory, variant, response, session_id, model, root=ROOT):
    directory, manifest, _ = context(directory, root)
    if variant not in VARIANTS or not session_id.strip() or not model.strip():
        raise ValueError("Invalid variant/session/model")
    raw = Path(response).read_text(encoding="utf-8")
    if not raw.strip():
        raise ValueError("Empty response")
    other = "team" if variant == "baseline" else "baseline"
    other_receipt = directory / (other + "-receipt.json")
    if other_receipt.exists() and read_json(other_receipt)["session_id"] == session_id:
        raise ValueError("Use distinct sessions")
    saved = directory / (variant + "-raw.txt")
    if saved.exists() or (directory / (variant + "-receipt.json")).exists():
        raise ValueError("Existing receipt or output; reconcile before retry")
    write_new(saved, raw)
    receipt = {
        "variant": variant, "session_id": session_id, "model_reported": model,
        "prompt_sha256": manifest["prompt_hashes"][variant], "response_sha256": digest(saved),
        "created_utc": now(), "runtime_verified": False,
        "contract_sha256": manifest["contract_sha256"],
    }
    dump_new(directory / (variant + "-receipt.json"), receipt)
    return receipt


def receipts(directory, manifest):
    found = {}
    for v in VARIANTS:
        path = directory / (v + "-receipt.json")
        if not path.exists():
            continue
        item = read_json(path)
        if (item["variant"] != v or item["contract_sha256"] != manifest["contract_sha256"]
                or item["prompt_sha256"] != manifest["prompt_hashes"][v]
                or item["response_sha256"] != digest(directory / (v + "-raw.txt"))):
            raise ValueError("Stale response receipt: " + v)
        found[v] = item
    if len(found) == 2 and found["team"]["session_id"] == found["baseline"]["session_id"]:
        raise ValueError("Duplicate session")
    return found


def validate_review(value, case, found):
    reviewer = value.get("reviewer_id", "")
    if not isinstance(reviewer, str) or not reviewer.strip():
        raise ValueError("Missing reviewer ID")
    if set(found) != set(VARIANTS) or reviewer in {r["session_id"] for r in found.values()}:
        raise ValueError("Two distinct responses and separate reviewer required")
    for v in VARIANTS:
        items = value.get(v)
        if not isinstance(items, list) or len(items) != len(case["rubric"]):
            raise ValueError("Incomplete rubric: " + v)
        for item in items:
            if (not isinstance(item, dict) or item.get("status") not in STATES
                    or not isinstance(item.get("evidence"), str) or not item["evidence"].strip()):
                raise ValueError("Missing review evidence: " + v)


def review(directory, path, root=ROOT):
    directory, manifest, case = context(directory, root)
    found = receipts(directory, manifest)
    value = read_json(path)
    validate_review(value, case, found)
    value["response_hashes"] = {v: r["response_sha256"] for v, r in found.items()}
    value["receipt_hashes"] = {v: digest(directory / (v + "-receipt.json")) for v in VARIANTS}
    value["contract_sha256"] = manifest["contract_sha256"]
    value["case_id"] = case["id"]
    value["reviewed_utc"] = now()
    value["runtime_verified"] = False
    dump_new(directory / "review.json", value)
    return value


def status(directory, root=ROOT):
    directory, manifest, case = context(directory, root)
    found = receipts(directory, manifest)
    result = {"case_id": case["id"], "responses": sorted(found), "state": "unverified",
              "runtime_verified": False, "note": "Structure only; human semantic review is required."}
    path = directory / "review.json"
    if path.exists():
        value = read_json(path)
        validate_review(value, case, found)
        if (value["contract_sha256"] != manifest["contract_sha256"] or value["case_id"] != case["id"]
                or value["response_hashes"] != {v: r["response_sha256"] for v, r in found.items()}
                or value["receipt_hashes"] != {v: digest(directory / (v + "-receipt.json")) for v in VARIANTS}):
            raise ValueError("Stale review")
        result["state"] = "review_recorded"
        result["reported_scores"] = {v: {s: sum(x["status"] == s for x in value[v]) for s in sorted(STATES)}
                                     for v in VARIANTS}
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check")
    p = sub.add_parser("prepare")
    p.add_argument("case")
    p.add_argument("directory", type=Path)
    p = sub.add_parser("record")
    p.add_argument("directory", type=Path)
    p.add_argument("variant", choices=VARIANTS)
    p.add_argument("--response", required=True, type=Path)
    p.add_argument("--session-id", required=True)
    p.add_argument("--model", required=True)
    p = sub.add_parser("review")
    p.add_argument("directory", type=Path)
    p.add_argument("--review", required=True, type=Path)
    p = sub.add_parser("status")
    p.add_argument("directory", type=Path)
    a = parser.parse_args(argv)
    try:
        if a.command == "check":
            spec, contract, hashes = load()
            result = {"valid": True, "roles": len(spec["roles"]), "cases": len(spec["evaluations"]),
                      "artifact_count": len(hashes), "contract_sha256": contract, "runtime_verified": False}
        elif a.command == "prepare":
            result = prepare(a.case, a.directory)
        elif a.command == "record":
            result = record(a.directory, a.variant, a.response, a.session_id, a.model)
        elif a.command == "review":
            result = review(a.directory, a.review)
        else:
            result = status(a.directory)
    except (OSError, ValueError, KeyError, TypeError, StopIteration) as exc:
        print(json.dumps({"valid": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
