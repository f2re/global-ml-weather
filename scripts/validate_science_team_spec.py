#!/usr/bin/env python3
"""Read-only consistency check, not an agent runner or evidence authenticator."""

import argparse
import hashlib
import json
from pathlib import Path
import sys


class InvalidSpec(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise InvalidSpec(message)


def text(value, label):
    require(isinstance(value, str) and value.strip() not in ("", "TODO", "TBD"),
            f"{label}: provide a nonempty concrete string")
    return value


def records(spec, key):
    value = spec.get(key)
    require(isinstance(value, list), f"{key}: expected a list")
    require(all(isinstance(item, dict) for item in value), f"{key}: expected objects")
    return value


def identifiers(rows, label):
    ids = [text(row.get("id"), f"{label}.id") for row in rows]
    require(len(ids) == len(set(ids)), f"{label}: duplicate id")
    return set(ids)


def strings(value, label, nonempty=False):
    require(isinstance(value, list), f"{label}: expected a list")
    if nonempty:
        require(bool(value), f"{label}: must not be empty")
    for item in value:
        text(item, label)
    return value


def validate_v2_contract(spec, complete):
    human = spec.get("human_contract")
    require(isinstance(human, dict), "human_contract: expected an object")
    human_text = ("principal", "requester", "operator", "decision_owner",
                  "output_audience", "escalation_target", "conflict_policy")
    for key in human_text:
        require(isinstance(human.get(key), str), f"human_contract.{key}: expected a string")
        if complete:
            text(human[key], f"human_contract.{key}")
    for key in ("beneficiaries", "affected_parties"):
        strings(human.get(key), f"human_contract.{key}",
                nonempty=complete and key == "affected_parties")

    mandate = spec.get("mandate")
    require(isinstance(mandate, dict), "mandate: expected an object")
    for key in ("mission", "desired_state", "time_horizon"):
        require(isinstance(mandate.get(key), str), f"mandate.{key}: expected a string")
        if complete:
            text(mandate[key], f"mandate.{key}")
    for key in ("success_criteria", "priority_order", "hard_constraints",
                "soft_objectives", "resource_limits", "stop_conditions"):
        strings(mandate.get(key), f"mandate.{key}",
                nonempty=complete and key in ("success_criteria", "priority_order",
                                               "hard_constraints", "stop_conditions"))

    worldview = spec.get("worldview")
    require(isinstance(worldview, dict), "worldview: expected an object")
    for key in ("ethical_frame", "risk_posture", "pragmatic_stance", "tone", "challenge_policy"):
        require(isinstance(worldview.get(key), str), f"worldview.{key}: expected a string")
        if complete:
            text(worldview[key], f"worldview.{key}")
    for key in ("core_principles", "non_negotiables", "tradeoff_rules"):
        strings(worldview.get(key), f"worldview.{key}", nonempty=complete)
    cynicism = worldview.get("cynicism")
    require(isinstance(cynicism, dict), "worldview.cynicism: expected an object")
    require(cynicism.get("level") in ("unspecified", "none", "skeptical", "hard_nosed"),
            "worldview.cynicism.level: unknown value")
    require(isinstance(cynicism.get("meaning"), str), "worldview.cynicism.meaning: expected a string")
    if complete:
        require(cynicism["level"] != "unspecified", "worldview.cynicism.level: choose an explicit stance")
        text(cynicism["meaning"], "worldview.cynicism.meaning")
    strings(cynicism.get("boundaries"), "worldview.cynicism.boundaries", nonempty=complete)

    frame = spec.get("analysis_frame")
    require(isinstance(frame, dict), "analysis_frame: expected an object")
    modes = ("single", "multi_lens", "chord", "adversarial_review")
    require(frame.get("mode") in modes, "analysis_frame.mode: unknown mode")
    for key in ("rationale", "synthesis_rule"):
        require(isinstance(frame.get(key), str), f"analysis_frame.{key}: expected a string")
        if complete:
            text(frame[key], f"analysis_frame.{key}")
    for key in ("stakeholders", "time_horizons"):
        strings(frame.get(key), f"analysis_frame.{key}", nonempty=complete)
    require(type(frame.get("second_order_effects")) is bool,
            "analysis_frame.second_order_effects: expected boolean")
    lenses = frame.get("lenses")
    require(isinstance(lenses, list) and all(isinstance(item, dict) for item in lenses),
            "analysis_frame.lenses: expected a list of objects")
    if complete:
        lens_ids = identifiers(lenses, "analysis_frame.lenses")
        for lens in lenses:
            for key in ("standpoint", "question", "expected_output"):
                text(lens.get(key), f"analysis_frame.lenses.{key}")
        count = len(lens_ids)
        if frame["mode"] == "single":
            require(count == 1, "single analysis frame requires exactly one lens")
        elif frame["mode"] in ("multi_lens", "adversarial_review"):
            require(2 <= count <= 5, "multi-lens analysis requires 2–5 lenses")
        elif frame["mode"] == "chord":
            require(3 <= count <= 5, "chord analysis requires 3–5 lenses")


def local_file(root, value):
    value = text(value, "file path")
    relative = Path(value)
    require(not relative.is_absolute() and ".." not in relative.parts,
            f"file path must stay inside the system directory: {value}")
    candidate = root / relative
    require(candidate.resolve().is_relative_to(root.resolve()),
            f"file path resolves outside the system directory: {value}")
    require(candidate.is_file(), f"missing file: {value}")
    return candidate


def contract_digest(spec):
    # Evidence and operational progress must not create a self-referential hash.
    excluded = {"results", "readiness", "next_action", "deployment_evidence"}
    contract = {key: value for key, value in spec.items() if key not in excluded}
    payload = json.dumps(contract, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def validate(spec, root, ready=False, spec_path=None):
    spec_path = (spec_path or root / "system-spec.json").resolve()
    require(isinstance(spec, dict), "spec: expected an object")
    require(type(spec.get("schema_version")) is int and spec["schema_version"] in (1, 2),
            "schema_version: expected integer 1 or 2")
    states = ("draft", "designed", "implemented", "tested", "deployed")
    readiness = spec.get("readiness")
    require(readiness in states, "readiness: unknown state")
    if ready:
        require(readiness != "draft", "--ready: draft is not a ready contract")
    complete = ready or readiness != "draft"
    if complete:
        require(spec["schema_version"] == 2, "complete contracts require schema_version 2; migrate the human contract and role charters")
    if spec["schema_version"] == 2:
        validate_v2_contract(spec, complete)
    text(spec.get("spec_version"), "spec_version")
    text(spec.get("next_action"), "next_action")
    for key in ("inputs", "outputs", "invariants"):
        strings(spec.get(key), key, nonempty=complete and key != "invariants")
    for key in ("system_id", "objective", "audience"):
        require(isinstance(spec.get(key), str), f"{key}: expected a string")
        if complete:
            text(spec[key], key)

    for row in records(spec, "known_answers"):
        for key in ("question", "answer", "source"):
            text(row.get(key), f"known_answers.{key}")
    for row in records(spec, "assumptions"):
        for key in ("statement", "impact_if_wrong"):
            text(row.get(key), f"assumptions.{key}")
    for row in records(spec, "decisions"):
        for key in ("decision", "reason"):
            text(row.get(key), f"decisions.{key}")
    questions = records(spec, "open_questions")
    identifiers(questions, "open_questions")
    for question in questions:
        text(question.get("question"), "open_questions.question")
        require(type(question.get("blocking")) is bool, "open_questions.blocking: expected boolean")
        require(not (complete and question["blocking"]), "ready contract has a blocking question")

    architecture = spec.get("architecture")
    require(isinstance(architecture, dict), "architecture: expected an object")
    modes = ("undecided", "single_prompt", "sequential", "parallel", "orchestrated")
    require(architecture.get("mode") in modes, "architecture.mode: unknown mode")
    if complete:
        require(architecture["mode"] != "undecided", "architecture is undecided")
        text(architecture.get("rationale"), "architecture.rationale")
        text(architecture.get("runtime"), "architecture.runtime")
    require(architecture.get("model_verification") in ("unverified", "runtime_recorded"),
            "architecture.model_verification: unknown status")
    if architecture["model_verification"] == "runtime_recorded":
        local_file(root, architecture.get("model_evidence_file"))
    budget = spec.get("budget")
    require(isinstance(budget, dict), "budget: expected an object")
    for key, minimum in (("max_active_agents", 1), ("max_repair_rounds", 0)):
        require(type(budget.get(key)) is int and budget[key] >= minimum,
                f"budget.{key}: invalid integer")
    require(budget.get("enforcement") in ("planning_only", "runtime_enforced"),
            "budget.enforcement: unknown status")
    if budget["enforcement"] == "runtime_enforced":
        local_file(root, budget.get("enforcement_evidence_file"))

    requirements = records(spec, "requirements")
    requirement_ids = identifiers(requirements, "requirements")
    for requirement in requirements:
        text(requirement.get("description"), "requirements.description")
        require(type(requirement.get("required")) is bool, "requirements.required: expected boolean")
    roles = records(spec, "roles")
    role_ids = identifiers(roles, "roles")
    analysis_lens_ids = ({lens["id"] for lens in spec["analysis_frame"]["lenses"]}
                         if spec["schema_version"] == 2 else set())
    dependencies = {}
    checked_paths = set()
    for role in roles:
        for key in ("function", "done_when"):
            text(role.get(key), f"roles.{key}")
        for key in ("inputs", "outputs", "tools", "permissions", "depends_on"):
            strings(role.get(key), f"roles.{key}", nonempty=key in ("inputs", "outputs"))
        if spec["schema_version"] == 2:
            charter = role.get("role_contract")
            require(isinstance(charter, dict), "role.role_contract: expected an object")
            human_targets = ("principal", "decision_owner", "operator", "requester")
            require(isinstance(charter.get("accountable_to"), str),
                    "role.role_contract.accountable_to: expected a string")
            if complete:
                require(charter["accountable_to"] in human_targets,
                        "role.role_contract.accountable_to: must name a human authority")
            reports_to = charter.get("reports_to")
            require(isinstance(reports_to, str), "role.role_contract.reports_to: expected a string")
            if complete:
                text(reports_to, "role.role_contract.reports_to")
            require(type(charter.get("autonomy_level")) is int and 0 <= charter["autonomy_level"] <= 3,
                    "role.role_contract.autonomy_level: expected integer 0–3")
            require(isinstance(charter.get("worldview_lens"), str),
                    "role.role_contract.worldview_lens: expected a string")
            if complete:
                text(charter["worldview_lens"], "role.role_contract.worldview_lens")
            perspectives = strings(charter.get("perspectives"), "role.role_contract.perspectives",
                                     nonempty=complete)
            for key in ("decision_rights", "escalate_when"):
                strings(charter.get(key), f"role.role_contract.{key}",
                        nonempty=complete)
            if complete:
                require(set(perspectives) <= analysis_lens_ids,
                        "role.role_contract.perspectives: references an unknown analysis lens")
            persona = charter.get("persona")
            require(isinstance(persona, dict), "role.role_contract.persona: expected an object")
            for key in ("name", "voice", "stance", "humor"):
                require(isinstance(persona.get(key), str),
                        f"role.role_contract.persona.{key}: expected a string")
                if complete:
                    text(persona[key], f"role.role_contract.persona.{key}")
        else:
            reports_to = None
        require(set(role["depends_on"]) <= role_ids, "role has an unknown dependency")
        dependencies[role["id"]] = role["depends_on"]
        local_file(root, role.get("prompt_file"))
        checked_paths.add(role["prompt_file"])
    if complete and spec["schema_version"] == 2:
        human_targets = ("principal", "decision_owner", "operator", "requester")
        for role in roles:
            require(role["role_contract"]["reports_to"] in role_ids or role["role_contract"]["reports_to"] in human_targets,
                    "role.role_contract.reports_to: unknown parent role or human authority")
        reporting = {role["id"]: role["role_contract"]["reports_to"] for role in roles}
        for role_id in role_ids:
            visited = set()
            cursor = role_id
            while cursor in reporting:
                require(cursor not in visited, "role reporting lines contain a cycle")
                visited.add(cursor)
                cursor = reporting[cursor]
    remaining = set(role_ids)
    while remaining:
        available = {key for key in remaining if not (set(dependencies[key]) & remaining)}
        require(bool(available), "role dependencies contain a cycle")
        remaining -= available
    if complete:
        require(bool(roles) and bool(requirements), "ready contract needs roles and requirements")
        require(any(item["required"] for item in requirements), "at least one requirement must be mandatory")
        if architecture["mode"] == "single_prompt":
            require(len(roles) == 1, "single_prompt requires exactly one role")

    artifacts = records(spec, "artifacts")
    identifiers(artifacts, "artifacts")
    for artifact in artifacts:
        local_file(root, artifact.get("path"))
        checked_paths.add(artifact["path"])
    if complete:
        require(bool(artifacts), "ready contract needs deliverable artifacts")
    if readiness in ("implemented", "tested", "deployed"):
        for value in strings(spec.get("implementation_files"), "implementation_files", nonempty=True):
            local_file(root, value)
            checked_paths.add(value)

    # The contract can be listed as a deliverable, but is bound by its canonical
    # digest rather than a full-file hash containing that very same hash.
    checked_paths = {path for path in checked_paths if local_file(root, path).resolve() != spec_path}

    evaluations = records(spec, "evaluations")
    evaluation_ids = identifiers(evaluations, "evaluations")
    covered = set()
    mandatory_requirements = {item["id"] for item in requirements if item["required"]}
    mandatory_evaluations = set()
    for case in evaluations:
        for key in ("kind", "input", "expected", "method"):
            text(case.get(key), f"evaluations.{key}")
        criteria = strings(case.get("criteria"), "evaluations.criteria", nonempty=True)
        require(set(criteria) <= requirement_ids, "evaluation references an unknown requirement")
        covered.update(criteria)
        if set(criteria) & mandatory_requirements:
            mandatory_evaluations.add(case["id"])
    if complete:
        require({"typical", "boundary", "failure"} <= {case["kind"] for case in evaluations},
                "include typical, boundary and failure evaluations")
        require(mandatory_requirements <= covered, "mandatory requirement has no evaluation")

    selected = records(spec, "selected_cases")
    identifiers(selected, "selected_cases")
    for case in selected:
        require(case.get("origin") in ("observed", "reported", "published", "synthetic"),
                "selected_cases.origin: unknown origin")
        require(case.get("outcome") in ("success", "failure", "mixed", "untested"),
                "selected_cases.outcome: unknown outcome")
        for key in ("mechanism", "differences", "decision"):
            text(case.get(key), f"selected_cases.{key}")
        tests = strings(case.get("tests"), "selected_cases.tests", nonempty=True)
        require(set(tests) <= evaluation_ids, "selected case references an unknown evaluation")

    results = records(spec, "results")
    result_ids = [text(row.get("evaluation_id"), "results.evaluation_id") for row in results]
    require(len(result_ids) == len(set(result_ids)), "duplicate evaluation result")
    require(set(result_ids) <= evaluation_ids, "result references an unknown evaluation")
    digest = contract_digest(spec)
    for result in results:
        require(result.get("status") in ("pass", "fail", "unverified"), "unknown result status")
        require(result.get("spec_version") == spec["spec_version"], "stale result: spec_version differs")
        require(result.get("contract_sha256") == digest, "stale result: contract digest differs")
        evidence = local_file(root, result.get("evidence_file"))
        require(bool(evidence.read_bytes().strip()), "evidence file is empty")
        hashes = result.get("artifact_hashes")
        require(isinstance(hashes, dict), "artifact_hashes: expected an object")
        require(checked_paths <= set(hashes), "result does not bind every deliverable file")
        for path, expected in hashes.items():
            file = local_file(root, path)
            require(file.resolve() != spec_path,
                    "bind the spec through contract_sha256, not artifact_hashes")
            actual = hashlib.sha256(file.read_bytes()).hexdigest()
            require(expected == actual, f"stale artifact hash: {path}")
    if readiness in ("tested", "deployed"):
        require(mandatory_evaluations <= set(result_ids), "tested readiness needs all mandatory evaluation results")
        require(all(row["status"] == "pass" for row in results
                    if row["evaluation_id"] in mandatory_evaluations),
                "tested readiness requires passing mandatory evaluations")
    if readiness == "deployed":
        local_file(root, spec.get("deployment_evidence"))
    return digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("--ready", action="store_true", help="Require a complete contract for a pilot")
    args = parser.parse_args()
    try:
        spec = json.loads(args.spec.read_text(encoding="utf-8"))
        digest = validate(spec, args.spec.parent, ready=args.ready, spec_path=args.spec)
    except (InvalidSpec, OSError, ValueError, RecursionError) as error:
        print(json.dumps({"valid": False, "error": str(error)}, ensure_ascii=False))
        return 1
    print(json.dumps({"valid": True, "check": "structure_and_local_evidence_binding",
                      "readiness_claim": spec["readiness"], "contract_sha256": digest,
                      "runtime_verified": False,
                      "note": "Read primary evidence separately; this check does not run agents or authenticate logs."},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
