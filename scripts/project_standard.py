"""Project catalog and fail-closed planning route; no training or LLM execution."""
from __future__ import annotations
import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
import sys

if __package__:
    from . import scientific_preflight
else:
    import scientific_preflight

ROOT = Path(__file__).resolve().parents[1]
LIFECYCLES = {"reference", "candidate", "component", "control", "historical", "synthetic-only"}
PURPOSES = {"research", "smoke", "reproduce", "operational"}


def read(root, path):
    return json.loads((root / path).read_text(encoding="utf-8"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def safe_file(root, name):
    p = root / name
    require(isinstance(name, str) and not Path(name).is_absolute()
            and ".." not in Path(name).parts and p.resolve().is_relative_to(root.resolve())
            and p.is_file(), "Missing or unsafe repository path: " + str(name))
    return p


def indexed(items):
    result = {item["id"]: item for item in items}
    require(len(result) == len(items), "Duplicate catalog ID")
    return result


def load(root=ROOT):
    cat = read(root, "standard/catalog.json")
    spec = read(root, "system-spec.json")
    require(cat["standard_id"] == "GLOBAL-WEATHER-STD-1", "Unknown standard")
    models, skills, roles = map(indexed, (cat["models"], cat["skills"], spec["roles"]))
    require(len(roles) == 9, "Canonical role set changed without migration")
    require(set(p.stem for p in (root / ".codex/agents").glob("*.toml")) == set(roles),
            "Unexpected Codex role")
    require(set(p.stem for p in (root / ".claude/agents").glob("*.md")) == set(roles),
            "Unexpected Claude role")
    for name, role in roles.items():
        safe_file(root, role["prompt_file"])
        for path in (f".codex/agents/{name}.toml", f".claude/agents/{name}.md"):
            body = safe_file(root, path).read_text(encoding="utf-8")
            require(role["prompt_file"] in body and "GLOBAL-WEATHER-OPS-1" in body
                    and "05-ecosystem-compatibility.md" in body
                    and "standard/catalog.json" in body and "bypassPermissions" not in body,
                    "Broken or elevated native adapter: " + path)
    for platform in (".agents", ".claude"):
        actual = {p.parent.name for p in (root / platform / "skills").glob("*/SKILL.md")}
        require(actual == set(skills), "Unexpected skill directory in " + platform)
    for name, skill in skills.items():
        require(skill["owner"] in roles and set(skill["reviewers"]) <= set(roles)
                and skill["owner"] not in skill["reviewers"], "Invalid role route: " + name)
        canonical = safe_file(root, skill["canonical"]).read_text(encoding="utf-8")
        adapter = safe_file(root, skill["claude"]).read_text(encoding="utf-8")
        require("name: " + name + "\n" in canonical and "## Patterns" in canonical
                and "## Anti-patterns" in canonical and len(canonical.encode()) <= 20000,
                "Invalid canonical skill: " + name)
        require(skill["canonical"] in adapter and len(adapter.encode()) < 1200,
                "Claude skill must reference canonical body")
        for path in skill["refs"]:
            safe_file(root, path)
    for name, model in models.items():
        state = model["lifecycle"]
        require(state in LIFECYCLES and set(model["dependencies"]) <= set(models),
                "Invalid lifecycle or dependency: " + name)
        require(set(model["purposes"]) <= PURPOSES and "operational" not in model["purposes"]
                and model["scientific_acceptance"] is False, "Unexpected operational promotion")
        if state == "historical":
            require(model["purposes"] == ["reproduce"], "Historical model in active route")
        if state == "synthetic-only":
            require("research" not in model["purposes"], "Synthetic source admitted as real research")
        source = safe_file(root, model["source"])
        classes = {n.name for n in ast.parse(source.read_text(encoding="utf-8")).body
                   if isinstance(n, ast.ClassDef)}
        require(model["symbol"] in classes, "Missing model class: " + name)
        for path in model["entrypoints"] + model["configs"] + [model["evidence_doc"]]:
            safe_file(root, path)
    pending = set(models)
    while pending:
        ready = {m for m in pending if not set(models[m]["dependencies"]) & pending}
        require(bool(ready), "Model dependency cycle")
        pending -= ready
    require({m["id"] for m in models.values() if m["lifecycle"] == "reference"}
            == {cat["active"]["reference"]}, "Multiple reference models")
    require({m["id"] for m in models.values() if m["lifecycle"] == "candidate"}
            == {cat["active"]["target_candidate"]}, "Multiple target candidates")
    require(cat["active"]["operational"] is None, "No operational acceptance in this standard")
    for item in cat["historical_config_aliases"]:
        alias = safe_file(root, item["path"])
        target = safe_file(root, item["target"])
        require(alias.is_symlink() and alias.resolve() == target.resolve()
                and not target.is_symlink(), "Legacy alias must resolve to canonical file")
    return cat, models, skills, roles


def plan(skill_id, model_id, purpose, *, allow_legacy=False, root=ROOT):
    cat, models, skills, roles = load(root)
    require(skill_id in skills and model_id in models and purpose in PURPOSES,
            "Unknown skill, model or purpose")
    model, skill = models[model_id], skills[skill_id]
    require(purpose != "operational", "No independently qualified operational model")
    require(purpose in model["purposes"], "Lifecycle forbids this purpose")
    require(purpose != "reproduce" or allow_legacy,
            "Historical reproduction requires --allow-legacy and explicit model selection")
    return {"standard": cat["standard_id"], "catalog_version": cat["version"],
            "status": "plan_only", "execution_authorized": False, "model": model_id,
            "lifecycle": model["lifecycle"], "purpose": purpose,
            "skill": skill["canonical"], "owner": skill["owner"],
            "reviewers": skill["reviewers"], "roles": [skill["owner"]] + skill["reviewers"],
            "read_first": ["AGENTS.md", "agents/OPERATING_CONTRACT.md",
                           "agents/science-team/CHARTER.md", "standard/PARADIGM.md",
                           skill["canonical"], *skill["refs"]],
            "entrypoints_for_inspection_only": model["entrypoints"],
            "configs_for_inspection_only": model["configs"],
            "experiment_template": "standard/experiment-template.json",
            "blockers": [b for b in cat["known_blockers"] if b["model"] == model_id],
            "scientific_acceptance": False,
            "note": "Plan only. Separate operator approval, budget and evidence required."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="cmd", required=True)
    subs.add_parser("check")
    p = subs.add_parser("list")
    p.add_argument("kind", choices=["models", "skills", "agents"])
    p = subs.add_parser("describe")
    p.add_argument("kind", choices=["model", "skill", "agent"])
    p.add_argument("id")
    p = subs.add_parser("plan")
    p.add_argument("skill")
    p.add_argument("--model", default="joint-physical")
    p.add_argument("--purpose", default="research", choices=sorted(PURPOSES))
    p.add_argument("--allow-legacy", action="store_true")
    p = subs.add_parser("check-acceptance", help="Check the coupled research preregistration")
    p.add_argument("passport", type=Path)
    a = parser.parse_args(argv)
    try:
        cat, models, skills, roles = load()
        if a.cmd == "check-acceptance":
            payload = a.passport.read_bytes()
            blockers = scientific_preflight.check(
                json.loads(payload), mandate_revision=f"{cat['standard_id']}@{cat['version']}",
            )
            result = {
                "status": "blocked" if blockers else "ready_for_independent_review",
                "passport_sha256": sha256(payload).hexdigest(),
                "blockers": blockers,
                "execution_authorized": False,
                "scientific_acceptance": False,
            }
        elif a.cmd == "check":
            result = {"valid": True, "version": cat["version"], "models": len(models),
                      "skills": len(skills), "agents": len(roles), "active": cat["active"],
                      "scientific_acceptance": False, "runtime_verified": False}
        elif a.cmd == "list":
            group = {"models": models, "skills": skills, "agents": roles}[a.kind]
            result = list(group.values())
        elif a.cmd == "describe":
            result = {"model": models, "skill": skills, "agent": roles}[a.kind][a.id]
        else:
            result = plan(a.skill, a.model, a.purpose, allow_legacy=a.allow_legacy)
    except (ValueError, OSError, KeyError, TypeError, SyntaxError) as exc:
        print(json.dumps({"valid": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 2 if a.cmd == "check-acceptance" and result["blockers"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
