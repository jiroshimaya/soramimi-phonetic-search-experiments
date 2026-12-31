"""Resume synchronous evaluations against externally verified daily free usage.

The caller must verify enrollment, eligible models and organization-wide usage.
Reservations use UTF-8 bytes plus framing, not a proven provider token bound.
Individual failures are isolated. Known output failures have bounded retries;
ambiguous calls keep their reservations and are never automatically retried.
"""

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import fcntl
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import time
from typing import Mapping

ELIGIBLE = {
    "gpt-5.6-sol": "premium",
    "gpt-5.6-terra": "small",
    "gpt-5.6-luna": "small",
}
CAPS = {"premium": 1_000_000, "small": 10_000_000}
PIN = "6072e13bed37dd2f8eb780e61b6154d21cff2e31"
PROMPTS = ("simple", "detailed", "step_by_step")
EFFORT_CAPS = {"none": 1000, "medium": 24_000}
VARIANTS = ("v1", "v2", "v3", "v4", "v5")
MAX_ATTEMPTS = 3


@dataclass(frozen=True)
class RunPolicy:
    """Expected model groups and effort limits, independent of verified usage."""

    model_groups: Mapping[str, str]
    effort_caps: Mapping[str, int]
    retry_first: bool = False


DEFAULT_POLICY = RunPolicy(ELIGIBLE, EFFORT_CAPS)


class OutputValidationError(ValueError):
    """The response has known usage but no usable ranking."""


def attempt_records(state):
    for records in state.get("attempt_history", {}).values():
        yield from records
    yield from state["requests"].values()


def retryable(record):
    return (
        record["status"] == "output_failed" and record.get("attempt", 1) < MAX_ATTEMPTS
    )


def utc_now():
    return datetime.now(timezone.utc)


def canonical(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode()


def sha256(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    directory = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


@contextmanager
def exclusive_lock(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Another runner holds the checkpoint lock") from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def job_definitions(manifest, *, policy=DEFAULT_POLICY):
    if manifest.get("schema_version", 1) == 1:
        if "medium" not in policy.effort_caps:
            raise ValueError("Legacy manifests require medium reasoning")
        return {
            model: {
                "job_id": model,
                "model": model,
                "reasoning_effort": "medium",
                "prompt_template": "step_by_step",
                "prompt_variant": "v1",
            }
            for model in policy.model_groups
        }
    if manifest.get("schema_version") != 2:
        raise ValueError("Unsupported evaluation manifest version")
    jobs = manifest["jobs"]
    expected = set(product(policy.model_groups, policy.effort_caps, PROMPTS, VARIANTS))
    observed = {
        (j["model"], j["reasoning_effort"], j["prompt_template"], j["prompt_variant"])
        for j in jobs
    }
    if observed != expected or len(jobs) != len(expected):
        raise ValueError(
            f"Expected the complete {len(expected)}-job primary comparison"
        )
    indexed = {job["job_id"]: job for job in jobs}
    if len(indexed) != len(jobs):
        raise ValueError("Duplicate comparison job identifier")
    for key, job in indexed.items():
        expected_id = "__".join(
            job[field]
            for field in (
                "model",
                "reasoning_effort",
                "prompt_template",
                "prompt_variant",
            )
        )
        if key != expected_id:
            raise ValueError("Noncanonical comparison job identifier")
    return indexed


def request_job_id(manifest, request):
    return (
        request["job_id"]
        if manifest.get("schema_version", 1) == 2
        else request["body"]["model"]
    )


def validate_manifest(manifest, *, policy=DEFAULT_POLICY):
    if manifest["dataset"]["commit"] != PIN or len(manifest["queries"]) != 150:
        raise ValueError("Expected pinned full 150-query manifest")
    if manifest["dataset"]["sha256"] != sha256(manifest["queries"]):
        raise ValueError("Dataset hash mismatch")
    for index, query in enumerate(manifest["queries"]):
        if query["query_index"] != index or len(query["candidate_words"]) != 100:
            raise ValueError("Query index/candidate count mismatch")
        if query["sha256"] != sha256({k: v for k, v in query.items() if k != "sha256"}):
            raise ValueError("Query hash mismatch")
    seen = set()
    jobs = job_definitions(manifest, policy=policy)
    expected_messages = {}
    if manifest.get("schema_version", 1) == 2:
        from prompt_variations import PROMPT_VARIATIONS
        from reranker import build_rerank_messages, get_prompt_config

        for key, job in jobs.items():
            config = get_prompt_config(job["prompt_template"])
            instructions = (
                config.prompt_instructions
                if job["prompt_variant"] == "v1"
                else PROMPT_VARIATIONS[job["prompt_template"]][job["prompt_variant"]]
            )
            fields = {
                "prompt_instructions": instructions.strip(),
                "prompt_example_suffix": config.prompt_example_suffix.strip(),
                "user_prompt_template": config.user_prompt_template,
            }
            if any(job[name] != value for name, value in fields.items()) or (
                job["prompt_sha256"] != sha256(fields)
            ):
                raise ValueError("Comparison job prompt metadata mismatch")
            expected_messages[key] = build_rerank_messages(
                [q["query"] for q in manifest["queries"]],
                [q["candidate_words"] for q in manifest["queries"]],
                topn=10,
                prompt_template=job["prompt_template"],
                input_transform="none",
                **fields,
            )
    counts = {key: 0 for key in jobs}
    for request in manifest["requests"]:
        body = request["body"]
        if request["body_sha256"] != sha256(body):
            raise ValueError("Request hash mismatch")
        if body["model"] not in policy.model_groups:
            if manifest.get("schema_version", 1) == 2:
                raise ValueError("Ineligible model in executable primary comparison")
            continue
        key = request_job_id(manifest, request)
        job = jobs[key]
        if body["model"] != job["model"]:
            raise ValueError("Request model differs from comparison job")
        if (
            type(request["query_index"]) is not int
            or not 0 <= request["query_index"] < 150
        ):
            raise ValueError("Invalid query index")
        if manifest.get("schema_version", 1) == 2 and request["request_id"] != (
            f"{key}__q{request['query_index']:04d}"
        ):
            raise ValueError("Noncanonical comparison request identifier")
        query = manifest["queries"][request["query_index"]]
        if (
            expected_messages
            and body["messages"] != expected_messages[key][request["query_index"]]
        ):
            raise ValueError("Request messages differ from comparison job")
        identity = (key, request["query_index"])
        if identity in seen or request["query_sha256"] != query["sha256"]:
            raise ValueError("Duplicate or mismatched request")
        seen.add(identity)
        counts[key] += 1
        if set(body) != {
            "model",
            "messages",
            "reasoning_effort",
            "max_completion_tokens",
            "response_format",
        }:
            raise ValueError("Unexpected request parameters")
        if (
            body["reasoning_effort"] != job["reasoning_effort"]
            or body["max_completion_tokens"]
            != policy.effort_caps[job["reasoning_effort"]]
        ):
            raise ValueError(
                "Reasoning effort or output cap differs from comparison job"
            )
        schema = body["response_format"].get("json_schema", {})
        if (
            body["response_format"].get("type") != "json_schema"
            or schema.get("strict") is not True
        ):
            raise ValueError("Expected strict structured output")
    if any(count != 150 for count in counts.values()):
        raise ValueError("Expected 150 requests per comparison job")
    ids = [request["request_id"] for request in manifest["requests"]]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate request identifiers")


def validate_baseline(baseline, now, *, policy=DEFAULT_POLICY):
    verified = datetime.fromisoformat(baseline["verified_at"].replace("Z", "+00:00"))
    if verified.tzinfo is None or not 0 <= (now - verified).total_seconds() <= 900:
        raise ValueError(
            "Organization usage must be freshly verified within 15 minutes"
        )
    if (
        baseline["date"] != now.date().isoformat()
        or verified.astimezone(timezone.utc).date() != now.date()
    ):
        raise ValueError("A new verified UTC-day organization baseline is required")
    if (
        not baseline.get("organization_id")
        or not baseline.get("project_id")
        or baseline.get("sharing_enabled") is not True
    ):
        raise ValueError("Verified organization and enabled sharing are required")
    if set(baseline["eligible_models"]) != set(policy.model_groups):
        raise ValueError("Free eligibility must match the configured models")
    if set(baseline["groups"]) != set(CAPS):
        raise ValueError("Both free token groups are required")
    for group, cap in CAPS.items():
        values = baseline["groups"][group]
        unsettled = values.get("unsettled_usage_reservation", 0)
        if (
            values["cap"] != cap
            or type(values["used"]) is not int
            or not 0 <= values["used"] <= cap
            or type(unsettled) is not int
            or unsettled < 0
        ):
            raise ValueError("Unexpected daily cap or organization usage")


def reconcile_state(manifest, baseline, state):
    if state is None:
        state = {
            "manifest_sha256": sha256(manifest),
            "organization_id": baseline["organization_id"],
            "project_id": baseline["project_id"],
            "days": {},
            "requests": {},
        }
    if (
        state["manifest_sha256"] != sha256(manifest)
        or state["organization_id"] != baseline["organization_id"]
        or state["project_id"] != baseline["project_id"]
    ):
        raise ValueError("Checkpoint manifest or organization mismatch")
    for row in attempt_records(state):
        if row["status"] not in {"completed", "output_failed", "unknown", "pending"}:
            raise ValueError("Unsupported request status")
    if state["days"] and baseline["date"] < max(state["days"]):
        raise ValueError("UTC day rollback refused")
    previous = state["days"].get(baseline["date"])
    used = {group: baseline["groups"][group]["used"] for group in CAPS}
    if previous and any(
        used[g] < previous["baseline"]["groups"][g]["used"] for g in CAPS
    ):
        raise ValueError("Observed organization usage rollback refused")
    accounted = {
        group: used[group]
        + baseline["groups"][group].get("unsettled_usage_reservation", 0)
        for group in CAPS
    }
    local_completed = {group: 0 for group in CAPS}
    for row in attempt_records(state):
        if row["date"] == baseline["date"]:
            local_completed[row["group"]] += (
                row["actual_tokens"]
                if row["status"] in {"completed", "output_failed"}
                else row["reservation"]
            )
    if any(accounted[g] < local_completed[g] for g in CAPS):
        raise ValueError(
            "Organization usage rollback refused: observed usage plus unsettled "
            "reservation is below locally confirmed tokens"
        )
    state["days"][baseline["date"]] = {
        "baseline": deepcopy(baseline),
        "accounted_usage": accounted,
    }
    return state


def response_tokens(raw):
    usage = raw["usage"]
    prompt, completion = usage["prompt_tokens"], usage["completion_tokens"]
    if any(type(value) is not int or value < 0 for value in (prompt, completion)):
        raise ValueError("Invalid response token usage")
    return prompt + completion


def parsed_result(raw, query):
    actual = response_tokens(raw)
    try:
        choice = raw["choices"][0]
        if choice["finish_reason"] != "stop" or choice["message"].get("refusal"):
            raise ValueError("Incomplete or refused response")
        indices = json.loads(choice["message"]["content"])["reranked"]
        if not isinstance(indices, list) or len(indices) < 10:
            raise ValueError("Expected at least ten candidate indices")
        indices = indices[:10]
        if (
            any(type(i) is not int or not 0 <= i < 100 for i in indices)
            or len(set(indices)) != 10
        ):
            raise ValueError("Expected ten distinct valid candidate indices")
    except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
        raise OutputValidationError("Response has no valid top-ten ranking") from exc
    return [query["candidate_words"][i] for i in indices], actual


def export_complete(manifest, state, output_dir, *, policy=DEFAULT_POLICY):
    from soramimi_phonetic_search_dataset.evaluate import calculate_recall

    jobs = job_definitions(manifest, policy=policy)
    grouped = {key: [] for key in jobs}
    for request in manifest["requests"]:
        if request["body"]["model"] in policy.model_groups:
            grouped[request_job_id(manifest, request)].append(request)
    for key, job in jobs.items():
        model = job["model"]
        requests = sorted(
            grouped[key],
            key=lambda r: r["query_index"],
        )
        records = [state["requests"].get(r["request_id"]) for r in requests]
        if len(records) != 150 or any(
            not row or row["status"] != "completed" for row in records
        ):
            continue
        attempts = [
            attempt
            for request in requests
            for attempt in state.get("attempt_history", {}).get(
                request["request_id"], []
            )
        ] + records
        rows = [
            {
                "query": q["query"],
                "ranked_words": row["ranked_words"],
                "positive_words": q["positive_words"],
            }
            for q, row in zip(manifest["queries"], records, strict=True)
        ]
        result = {
            "parameters": {
                "topn": 10,
                "rank_func": "llm_rerank",
                "execution_timestamp": utc_now().isoformat(),
                "metadata": {
                    "rerank_model_name": model,
                    "rerank_reasoning_effort": job["reasoning_effort"],
                    "rerank_prompt_template": job["prompt_template"],
                    "rerank_prompt_variant": job["prompt_variant"],
                    "job_id": key,
                    "prompt_sha256": job.get("prompt_sha256"),
                    "rerank_input_size": 100,
                    "rerank_backend": "openai_sync",
                    "max_completion_tokens": policy.effort_caps[
                        job["reasoning_effort"]
                    ],
                    "max_attempts": MAX_ATTEMPTS,
                    "returned_models": sorted(
                        {r.get("returned_model", model) for r in records}
                    ),
                    "dataset_commit": PIN,
                    "manifest_sha256": state["manifest_sha256"],
                    "dataset_sha256": manifest["dataset"]["sha256"],
                },
            },
            "metrics": {
                "recall": calculate_recall(
                    [r["ranked_words"] for r in rows],
                    [r["positive_words"] for r in rows],
                    topn=10,
                ),
                "execution_time": sum(r["duration_seconds"] for r in attempts),
                "metadata": {
                    "attempt_count": len(attempts),
                    "failed_attempt_count": len(attempts) - len(records),
                    "token_usage": {
                        "input_tokens": sum(
                            r["usage"]["prompt_tokens"] for r in attempts
                        ),
                        "completion_tokens": sum(
                            r["usage"]["completion_tokens"] for r in attempts
                        ),
                        "total_tokens": sum(r["actual_tokens"] for r in attempts),
                    },
                },
            },
            "results": rows,
        }
        filename = (
            f"016_{key}.json"
            if manifest.get("schema_version", 1) == 2
            else f"015_{model}_medium_step_by_step.json"
        )
        atomic_json(Path(output_dir) / filename, result)


def call_with_receipt(client, body, response_path):
    """Workers only call the provider and preserve their distinct raw receipt."""
    started = time.monotonic()
    response = client.chat.completions.create(**body)
    duration = time.monotonic() - started
    raw = response.model_dump(mode="json")
    atomic_json(response_path, raw)
    return raw, duration


def run(
    manifest,
    baseline,
    checkpoint,
    output_dir,
    client,
    max_requests=None,
    models=None,
    concurrency=1,
    *,
    policy=DEFAULT_POLICY,
):
    if type(concurrency) is not int or not 1 <= concurrency <= 16:
        raise ValueError("Concurrency must be an integer between 1 and 16")
    if max_requests is not None and (
        type(max_requests) is not int or max_requests <= 0
    ):
        raise ValueError("Maximum requests must be a positive integer")
    checkpoint = Path(checkpoint)
    model_groups = policy.model_groups
    selected = set(model_groups if models is None else models)
    if not selected or not selected.issubset(model_groups):
        raise ValueError("Select only approved eligible models")
    validate_manifest(manifest, policy=policy)
    validate_baseline(baseline, utc_now(), policy=policy)
    verified = datetime.fromisoformat(baseline["verified_at"].replace("Z", "+00:00"))
    with exclusive_lock(checkpoint.with_suffix(".lock")):
        state = json.loads(checkpoint.read_text()) if checkpoint.exists() else None
        state = reconcile_state(manifest, baseline, state)
        atomic_json(checkpoint, state)
        day = state["days"][baseline["date"]]
        remaining = [
            request
            for request in manifest["requests"]
            if request["body"]["model"] in selected
            and request["request_id"] not in state["requests"]
        ]
        retries = [
            request
            for request in manifest["requests"]
            if request["body"]["model"] in selected
            and request["request_id"] in state["requests"]
            and retryable(state["requests"][request["request_id"]])
        ]
        remaining = retries + remaining if policy.retry_first else remaining + retries
        inflight = {}
        sent = 0
        status = "complete_eligible_models"
        first_error = None

        def admission_pause(now):
            reset = (now + timedelta(days=1)).replace(
                hour=0, minute=0, second=0, microsecond=0
            )
            if (
                now.date().isoformat() != baseline["date"]
                or (reset - now).total_seconds() <= 660
            ):
                return "waiting_new_verified_UTC_baseline"
            if not 0 <= (now - verified).total_seconds() <= 900:
                return "waiting_fresh_account_baseline"
            return None

        def settle(future):
            # Only the coordinator updates the ledger and request records.
            request, record, body, response_path = inflight.pop(future)
            actual = None
            try:
                raw, duration = future.result()
                record["response_path"] = str(response_path)
                model = body["model"]
                if raw.get("model") != model and not str(
                    raw.get("model", "")
                ).startswith(model + "-"):
                    raise ValueError("Returned model differs from requested model")
                if body["reasoning_effort"] == "none" and (
                    (raw.get("usage", {}).get("completion_tokens_details") or {}).get(
                        "reasoning_tokens", 0
                    )
                    != 0
                ):
                    raise ValueError("Nonreasoning request returned reasoning tokens")
                actual = response_tokens(raw)
                if actual > record["reservation"]:
                    raise ValueError(
                        "Actual token usage exceeded conservative reservation"
                    )
                ranked, actual = parsed_result(
                    raw, manifest["queries"][request["query_index"]]
                )
            except OutputValidationError:
                record.update(
                    status="output_failed",
                    actual_tokens=actual,
                    usage=raw["usage"],
                    returned_model=raw["model"],
                    duration_seconds=duration,
                    error_type="OutputValidationError",
                )
                day["accounted_usage"][record["group"]] -= (
                    record["reservation"] - actual
                )
                atomic_json(checkpoint, state)
                if retryable(record):
                    remaining.append(request)
                return None
            except Exception as exc:
                if actual is not None and actual > record["reservation"]:
                    # A surprising provider usage report must not free capacity.
                    record["submitted_reservation"] = record["reservation"]
                    day["accounted_usage"][record["group"]] += (
                        actual - record["reservation"]
                    )
                    record["reservation"] = actual
                if response_path.exists():
                    record["response_path"] = str(response_path)
                record.update(status="unknown", error_type=type(exc).__name__)
                atomic_json(checkpoint, state)
                return None
            except BaseException as exc:
                # An interrupted call retains its durable pending reservation.
                return exc
            record.update(
                status="completed",
                ranked_words=ranked,
                actual_tokens=actual,
                usage=raw["usage"],
                returned_model=raw["model"],
                duration_seconds=duration,
            )
            day["accounted_usage"][record["group"]] -= record["reservation"] - actual
            atomic_json(checkpoint, state)
            print(
                json.dumps(
                    {
                        "request_id": request["request_id"],
                        "actual_tokens": actual,
                        "completed": sum(
                            r["status"] == "completed"
                            for r in state["requests"].values()
                        ),
                    }
                ),
                flush=True,
            )
            return None

        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            try:
                while remaining or inflight:
                    # Harvest all completed calls before considering more work.
                    for future in list(inflight):
                        if future.done():
                            error = settle(future)
                            if first_error is None:
                                first_error = error
                    if first_error is not None:
                        break
                    if status != "complete_eligible_models":
                        break
                    if not remaining:
                        if inflight:
                            wait(inflight, return_when=FIRST_COMPLETED)
                        continue
                    if max_requests is not None and sent >= max_requests:
                        status = "paused_request_limit"
                        break
                    now = utc_now()
                    pause = admission_pause(now)
                    if pause:
                        status = pause
                        break
                    if len(inflight) >= concurrency:
                        wait(inflight, return_when=FIRST_COMPLETED)
                        continue
                    admitted = False
                    for index, request in enumerate(remaining):
                        model = request["body"]["model"]
                        group = model_groups[model]
                        body = {**request["body"], "service_tier": "default"}
                        reservation = (
                            len(canonical(body)) + 1024 + body["max_completion_tokens"]
                        )
                        if day["accounted_usage"][group] + reservation > CAPS[group]:
                            continue
                        # Reconsider completed workers before reserving another call.
                        if any(future.done() for future in inflight):
                            admitted = True
                            break
                        previous_record = state["requests"].get(request["request_id"])
                        attempt = (
                            previous_record.get("attempt", 1) + 1
                            if previous_record
                            else 1
                        )
                        record = {
                            "status": "pending",
                            "attempt": attempt,
                            "job_id": request_job_id(manifest, request),
                            "date": baseline["date"],
                            "model": model,
                            "group": group,
                            "reservation": reservation,
                            "started_at": now.isoformat(),
                        }
                        if previous_record:
                            state.setdefault("attempt_history", {}).setdefault(
                                request["request_id"], []
                            ).append(previous_record)
                        state["requests"][request["request_id"]] = record
                        day["accounted_usage"][group] += reservation
                        atomic_json(checkpoint, state)
                        # Disk persistence can take time. A completed peer must be
                        # inspected, and time bounds must still hold, before submit.
                        pause = admission_pause(utc_now())
                        if pause or any(future.done() for future in inflight):
                            if previous_record:
                                state["requests"][request["request_id"]] = (
                                    previous_record
                                )
                                state["attempt_history"][request["request_id"]].pop()
                            else:
                                del state["requests"][request["request_id"]]
                            day["accounted_usage"][group] -= reservation
                            atomic_json(checkpoint, state)
                            if pause:
                                status = pause
                            admitted = True
                            break
                        response_path = (
                            checkpoint.parent
                            / (checkpoint.stem + "_responses")
                            / (
                                request["request_id"]
                                + (f"__attempt{attempt}" if attempt > 1 else "")
                                + ".json"
                            )
                        )
                        future = executor.submit(
                            call_with_receipt, client, body, response_path
                        )
                        inflight[future] = (request, record, body, response_path)
                        sent += 1
                        remaining.pop(index)
                        admitted = True
                        break
                    if not admitted:
                        if inflight:
                            # Actual usage releases reservations; retry deferred work.
                            wait(inflight, return_when=FIRST_COMPLETED)
                        else:
                            status = "waiting_next_UTC_reset_and_verified_baseline"
                            break
            except BaseException as exc:
                first_error = exc
            finally:
                # Submitted calls are never cancelled or retried. Preserve every
                # outcome, even after a peer fails or the coordinator is interrupted.
                while inflight:
                    try:
                        done, _ = wait(inflight, return_when=FIRST_COMPLETED)
                    except BaseException as exc:
                        if first_error is None:
                            first_error = exc
                        continue
                    for future in done:
                        try:
                            error = settle(future)
                        except BaseException as exc:
                            error = exc
                        if first_error is None:
                            first_error = error
        if first_error is not None:
            if not isinstance(first_error, Exception):
                raise first_error
            raise RuntimeError(
                "Request unresolved; reserved quota retained. Manual reconciliation required."
            ) from None
        waiting = set()
        for request in remaining:
            body = {**request["body"], "service_tier": "default"}
            group = model_groups[body["model"]]
            reservation = len(canonical(body)) + 1024 + body["max_completion_tokens"]
            if day["accounted_usage"][group] + reservation > CAPS[group]:
                waiting.add(group)
        if status == "complete_eligible_models":
            if any(
                r["model"] in selected and r["status"] != "completed"
                for r in state["requests"].values()
            ):
                status = "needs_review_selected_models"
            elif selected != set(model_groups):
                status = "complete_selected_models"
        state["status"] = status
        state["waiting_groups"] = sorted(waiting)
        unavailable = {
            value if isinstance(value, str) else value["model"]
            for value in manifest.get("unavailable_models", [])
        }
        state["excluded_models"] = sorted(
            ({r["body"]["model"] for r in manifest["requests"]} - set(model_groups))
            | unavailable
        )
        atomic_json(checkpoint, state)
        export_complete(manifest, state, output_dir, policy=policy)
        return {
            "status": status,
            "sent": sent,
            "completed": sum(
                r["status"] == "completed" for r in state["requests"].values()
            ),
            "waiting_groups": sorted(waiting),
            "excluded_models": state["excluded_models"],
        }


def main(*, policy=DEFAULT_POLICY):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-requests", type=int)
    parser.add_argument("--concurrency", type=int, choices=range(1, 17), default=1)
    parser.add_argument("--models", choices=list(policy.model_groups), nargs="+")
    args = parser.parse_args()
    if args.max_requests is not None and args.max_requests <= 0:
        parser.error("--max-requests must be positive")
    from openai import OpenAI

    baseline = json.loads(args.baseline.read_text())
    client = OpenAI(
        base_url="https://api.openai.com/v1",
        organization=baseline["organization_id"],
        project=baseline["project_id"],
        max_retries=0,
        timeout=600,
    )
    print(
        json.dumps(
            run(
                json.loads(args.manifest.read_text()),
                baseline,
                args.checkpoint,
                args.output_dir,
                client,
                args.max_requests,
                args.models,
                args.concurrency,
                policy=policy,
            )
        )
    )


if __name__ == "__main__":
    main()
