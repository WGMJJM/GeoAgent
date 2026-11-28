"""Run 身份、旧控制协议兼容与恢复保护的入口回归。"""

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from app.acceptance import TEST_USER, _application
from app.agent.context import ANSWER_PREFIX
from app.agent.tasks import TASK_FEEDBACK_PREFIX
from app.api.app import create_app
from app.core.models import (
    AgentRequest,
    Artifact,
    ArtifactKind,
    Dataset,
    DatasetKind,
    Run,
    RunStatus,
    TaskStatus,
    ToolCall,
    ToolMetadata,
)
from app.models import ModelAdapter, ModelResponse


def call(name, identifier, **arguments):
    return ModelResponse(tool_calls=[{
        "id": identifier, "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }])


class Sequence(ModelAdapter):
    supports_tools = True

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []

    async def complete(self, request):
        self.requests.append(request.model_copy(deep=True))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


@pytest.fixture
def session(tmp_path):
    app = _application(tmp_path)
    executions = []

    def probe(arguments, context):
        executions.append(context.call_id)
        return {"ok": True}

    app.tool_registry.register(ToolMetadata(
        name="gis.probe", description="Read-only GIS execution probe",
        input_schema={"type": "object", "properties": {}, "additionalProperties": False},
        requires_completion_review=False,
    ), probe)
    with TestClient(create_app(app)) as client:
        assert client.post("/api/v1/auth/register", json=TEST_USER).is_success
        yield app, client, executions


@pytest.mark.parametrize("malformed", [False, True])
def test_old_model_control_cannot_select_a_task_or_block_tools(session, malformed):
    app, client, executions = session
    text = '{"action":"associate_task","relation":"continue","task_id":"invented"'
    app.model_adapter = Sequence(ModelResponse(content=text if malformed else text + "}"),
                                 call("gis.probe", "probe"), ModelResponse(content=ANSWER_PREFIX + "done"))
    response = client.post("/api/v1/messages", json={"message": "Inspect the selected data."}).json()
    assert response["result"]["status"] == "SUCCESS"
    assert len(executions) == 1 and len(app.model_adapter.requests) == 3
    run = app.store.get_run(response["run"]["id"])
    assert not run.metadata.get("task_association_error")
    assert app.store.get_task(run.task_id).goal == "Inspect the selected data."
    assert "task_candidates" not in json.dumps(app.model_adapter.requests[0].messages)


def test_repeated_retired_control_stops_with_bounded_turns(session):
    app, client, executions = session
    legacy = ModelResponse(content='{"action":"associate_task","relation":"continue",')
    app.model_adapter = Sequence(legacy, legacy)
    data = client.post("/api/v1/messages", json={"message": "Inspect data."}).json()
    assert data["result"]["error"] == "MODEL_PROTOCOL_ERROR"
    assert len(app.model_adapter.requests) == 2 and not executions
    assert not data["run"]["metadata"].get("task_association_error")


def test_new_requests_get_independent_archives_and_idempotent_creation(session):
    app, client, _ = session
    app.model_adapter = Sequence(ModelResponse(content=ANSWER_PREFIX + "one"), ModelResponse(content=ANSWER_PREFIX + "two"))
    first = client.post("/api/v1/messages", json={"message": "First goal."}).json()["run"]
    second = client.post("/api/v1/messages", json={"message": "Second goal.", "conversation_id": first["conversation_id"]}).json()["run"]
    assert first["id"] != second["id"] and first["task_id"] != second["task_id"]
    with ThreadPoolExecutor(max_workers=4) as executor:
        ids = list(executor.map(lambda _: app.store.ensure_run_task(second["id"]).task_id, range(8)))
    assert set(ids) == {second["task_id"]}
    assert app.store.get_task(first["task_id"]).goal == "First goal."
    assert len(app.store.list_tasks(first["conversation_id"])) == 2


def test_waiting_run_resumes_after_stale_association_error(session):
    app, client, executions = session
    app.model_adapter = Sequence(
        call("agent.ask_user", "question", question="Which distance?"),
        call("gis.probe", "probe"), ModelResponse(content=ANSWER_PREFIX + "done"),
    )
    first = client.post("/api/v1/messages", json={"message": "Inspect data after my answer."}).json()
    run = app.store.get_run(first["run"]["id"])
    assert run.status is RunStatus.WAITING_USER
    app.store.save_run(run.model_copy(update={"metadata": {**run.metadata, "task_association_error": "stale conflict"}}))
    checkpoint = app.store.latest_checkpoint(run.id)
    checkpoint.state["protocol_feedback"] = [{"role": "system", "content": TASK_FEEDBACK_PREFIX + "must associate first"}]
    app.store.save_checkpoint(checkpoint)
    reply = client.post("/api/v1/messages", json={
        "message": "300 metres.", "conversation_id": run.conversation_id, "reply_to_run_id": run.id,
    }).json()
    assert reply["result"]["status"] == "SUCCESS" and reply["run"]["id"] == run.id
    assert reply["run"]["task_id"] == run.task_id and len(executions) == 1
    assert "task_association_error" not in reply["run"]["metadata"]
    assert all(not item["content"].startswith(TASK_FEEDBACK_PREFIX) for item in app.model_adapter.requests[-1].messages)


def test_explicit_reference_and_review_use_current_request(session):
    app, client, _ = session
    app.model_adapter = Sequence(ModelResponse(content=ANSWER_PREFIX + "old"), ModelResponse(content=ANSWER_PREFIX + "new"))
    old = client.post("/api/v1/messages", json={"message": "Old goal."}).json()["run"]
    new = client.post("/api/v1/messages", json={
        "message": "Explain only the old result.", "conversation_id": old["conversation_id"],
        "related_task_id": old["task_id"], "task_relation": "reference",
    }).json()["run"]
    assert old["task_id"] != new["task_id"]
    assert app.store.get_task(old["task_id"]).status is TaskStatus.SUCCEEDED
    request = app.store.latest_checkpoint(new["id"]).state["request"]
    assert request["referenced_run_ids"] == [old["id"]] and request["related_task_id"] is None
    from app.core.models import AgentRequest
    run = app.store.get_run(new["id"])
    run.metadata["task_relation"] = "continue"
    app.store.save_run(run.model_copy(update={"task_id": old["task_id"]}))
    reviewer = app.agent_loop.completion_reviewer
    prepared = reviewer.prepare(AgentRequest.model_validate(request), app.store.get_run(new["id"]), app.model_adapter, [], "new")
    assert json.loads(prepared.messages[-1]["content"])["original_request"] == "Explain only the old result."


def test_run_reference_permission_and_legacy_continue_rejected_before_execution(session):
    app, client, executions = session
    app.model_adapter = Sequence(ModelResponse(content=ANSWER_PREFIX + "old"))
    old = client.post("/api/v1/messages", json={"message": "Old."}).json()["run"]
    history = f"/api/v1/conversations/{old['conversation_id']}/messages"
    before = client.get(history).json()
    response = client.post("/api/v1/messages", json={
        "message": "Continue.", "conversation_id": old["conversation_id"],
        "related_task_id": old["task_id"], "task_relation": "continue",
    })
    assert response.status_code == 400 and not executions
    response = client.post("/api/v1/messages", json={"message": "Other chat.", "referenced_run_ids": [old["id"]]})
    assert response.status_code == 403
    assert len(app.store.list_runs()) == 1
    assert client.get(history).json() == before
    assert len(client.get("/api/v1/conversations").json()) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("during_publication", [False, True])
async def test_cancel_before_execution_starts_persists_terminal_result(tmp_path, during_publication):
    app = _application(tmp_path)
    app.start()
    app.model_adapter = Sequence()
    try:
        async def on_run(run):
            assert await app.run_manager.cancel(run.id)

        request = AgentRequest(user_input="Cancel before the first model call")
        run = await app.conversations.submit(request, on_run=on_run if during_publication else None)
        if not during_publication:
            # No suspension until cancel() waits for cleanup.
            assert await app.run_manager.cancel(run.id)
        result = await app.conversations.wait(run.id)
        saved = app.store.get_run(run.id)
        assert result.error == "CANCELLED" and saved.status is RunStatus.CANCELLED
        assert app.store.get_task(saved.task_id).status is TaskStatus.CANCELLED
        assert not app.run_manager.is_active(run.id) and not app.model_adapter.requests
        assert not app.store.list_tool_calls(run.id)
        assert [event.event_type for event in app.store.list_events(run.id)].count("RunCancelled") == 1
    finally:
        await app.close()


@pytest.mark.parametrize("status,pending_tool", [
    (RunStatus.BUDGET_EXCEEDED, None),
    (RunStatus.INTERRUPTED, None),
    (RunStatus.INTERRUPTED, "parent"),
    (RunStatus.INTERRUPTED, "child"),
])
def test_resume_rejection_preserves_run_and_explains_conflict(session, status, pending_tool):
    app, client, executions = session
    app.model_adapter = Sequence(ModelResponse(content=ANSWER_PREFIX + "First result"))
    info = client.post("/api/v1/messages", json={"message": "Original request."}).json()["run"]
    run = app.store.get_run(info["id"])
    app.run_manager.execution_timeout_seconds = 30
    app.store.save_run(run.model_copy(update={
        "status": status,
        "metadata": {**run.metadata, "execution_elapsed_seconds": 0 if pending_tool else 30},
    }))
    tool_run = run
    if pending_tool == "child":
        tool_run = Run(conversation_id=run.conversation_id, parent_run_id=run.id, agent_id="subagent:inspect")
        app.store.save_run(tool_run)
    if pending_tool:
        assert app.store.mark_tool_call_running(ToolCall(id="unconfirmed", name="gis.probe", run_id=tool_run.id))
    checkpoint = app.store.latest_checkpoint(run.id)
    response = client.post(f"/api/v1/runs/{run.id}/resume")
    assert response.status_code == 409, response.text
    assert ("副作用" if pending_tool else "预算") in response.json()["detail"]
    assert app.store.get_run(run.id).status is status
    assert app.store.latest_checkpoint(run.id) == checkpoint
    assert len(app.model_adapter.requests) == 1 and not executions


@pytest.mark.parametrize("inflight", [False, True])
def test_unknown_side_effect_and_inflight_tool_cannot_be_retried(session, inflight):
    app, client, _ = session
    app.model_adapter = Sequence(ModelResponse(content=ANSWER_PREFIX + "finished"))
    info = client.post("/api/v1/messages", json={"message": "Original."}).json()["run"]
    run = app.store.get_run(info["id"])
    if inflight:
        app.store.save_run(run.model_copy(update={"status": RunStatus.FAILED}))
        app.store.mark_tool_call_running(ToolCall(id="pending", run_id=run.id, name="gis.probe"))
    else:
        app.store.save_run(run.model_copy(update={"status": RunStatus.FAILED, "error": "SIDE_EFFECT_UNCERTAIN"}))
    response = client.post(f"/api/v1/runs/{run.id}/retry")
    assert response.status_code in {400, 409}
    assert len(app.model_adapter.requests) == 1


def test_shared_legacy_archive_cannot_block_or_overwrite_newer_run(session):
    app, client, _ = session
    app.model_adapter = Sequence(ModelResponse(content=ANSWER_PREFIX + "first"), ModelResponse(content=ANSWER_PREFIX + "second"))
    one = client.post("/api/v1/messages", json={"message": "one"}).json()["run"]
    two = client.post("/api/v1/messages", json={"message": "two", "conversation_id": one["conversation_id"]}).json()["run"]
    first = app.store.get_run(one["id"])
    archive = app.store.get_task(two["task_id"])
    first = first.model_copy(update={"task_id": archive.id, "status": RunStatus.INTERRUPTED})
    app.store.save_run_and_task(first, archive.model_copy(update={"status": TaskStatus.RUNNING}))
    assert app.store.get_run(first.id).status is RunStatus.INTERRUPTED
    assert app.store.get_task(archive.id) == archive


def test_failed_model_retry_resumes_same_run_without_repeating_tool(session):
    app, client, executions = session
    app.settings.max_model_retries = 0
    app.model_adapter = Sequence(call("gis.probe", "probe"), TimeoutError("interrupted model request"),
                                 ModelResponse(content=ANSWER_PREFIX + "done"))
    first = client.post("/api/v1/messages", json={"message": "Execute a probe once."}).json()
    assert first["result"]["error"] == "MODEL_UNAVAILABLE" and len(executions) == 1
    run_id = first["run"]["id"]
    app.settings.max_model_retries = 2
    retry = client.post(f"/api/v1/runs/{run_id}/retry")
    assert retry.is_success, retry.text
    assert retry.json()["result"]["status"] == "SUCCESS"
    assert retry.json()["run_id"] == run_id and len(executions) == 1
    assert len(app.store.list_runs()) == 1


def test_approval_still_precedes_execution_and_is_consumed_once(session):
    from app.core.models import RiskLevel

    app, client, executions = session

    def destructive(arguments, context):
        executions.append(context.call_id)
        return {"ok": True}

    app.tool_registry.register(ToolMetadata(
        name="gis.protected", description="Approval-required probe",
        risk_level=RiskLevel.DESTRUCTIVE, requires_completion_review=False,
        input_schema={"type": "object", "properties": {}, "additionalProperties": False},
    ), destructive)
    app.model_adapter = Sequence(call("gis.protected", "protected"), ModelResponse(content=ANSWER_PREFIX + "done"))
    first = client.post("/api/v1/messages", json={"message": "Run protected operation."}).json()
    assert first["result"]["error"] == "APPROVAL_REQUIRED" and not executions
    approval_id = first["result"]["needs_input"]["approval_id"]
    reply = client.post(f"/api/v1/approvals/{approval_id}/approve")
    assert reply.is_success, reply.text
    assert reply.json()["result"]["status"] == "SUCCESS" and len(executions) == 1
    duplicate = client.post(f"/api/v1/approvals/{approval_id}/approve")
    assert duplicate.status_code == 409 and len(executions) == 1


@pytest.mark.parametrize("failure,error,status,task_status,event", [
    (TimeoutError, "BUDGET_EXCEEDED", RunStatus.BUDGET_EXCEEDED, TaskStatus.BLOCKED, "RunDeadlineExceeded"),
    (asyncio.CancelledError, "CANCELLED", RunStatus.CANCELLED, TaskStatus.CANCELLED, "RunCancelled"),
    (ValueError, "RUNTIME_ERROR", RunStatus.FAILED, TaskStatus.FAILED, "RunFailed"),
])
def test_execution_failure_stops_children_and_saves_consistent_state(session, monkeypatch, failure, error, status, task_status, event):
    app, client, executions = session

    async def failed_loop(request, *, prepared, **options):
        app.store.save_run(Run(
            id="pending-child", parent_run_id=prepared.run.id, task_id=prepared.run.task_id,
            conversation_id=request.conversation_id, agent_id="subagent:pending",
        ))
        raise failure()

    monkeypatch.setattr(app.agent_loop, "run", failed_loop)
    response = client.post("/api/v1/messages", json={"message": "Execute the request."})
    assert response.is_success, response.text
    data = response.json()
    run = app.store.get_run(data["run"]["id"])
    assert data["result"]["error"] == error and run.status is status
    assert app.store.get_run("pending-child").status is RunStatus.CANCELLED
    assert app.store.get_task(run.task_id).status is task_status
    assert run.metadata["result"]["error"] == error and run.finished_at is not None
    assert "execution_deadline_at" not in run.metadata
    assert run.metadata["execution_elapsed_seconds"] >= 0
    assert len([item for item in app.store.list_events(run.id) if item.event_type == event]) == 1
    assert not executions


def test_cancel_waiting_run_uses_same_run_and_finishes_archive(session):
    app, client, executions = session
    app.model_adapter = Sequence(call("agent.ask_user", "question", question="Which input?"))
    first = client.post("/api/v1/messages", json={"message": "Analyze my data."}).json()
    run_id = first["run"]["id"]
    response = client.post(f"/api/v1/runs/{run_id}/cancel")
    assert response.is_success, response.text
    run = app.store.get_run(run_id)
    assert run.status is RunStatus.CANCELLED
    assert app.store.get_task(run.task_id).status is TaskStatus.CANCELLED
    assert run.metadata["result"]["error"] == "CANCELLED"
    assert len(app.model_adapter.requests) == 1 and not executions
    assert client.post(f"/api/v1/runs/{run_id}/cancel").status_code == 409


def test_delegated_execution_preserves_child_checkpoint_and_parent_archive(session):
    app, client, executions = session
    app.model_adapter = Sequence(
        call("agent.delegate", "delegate", subtasks=[{
            "id": "inspect", "goal": "Inspect the GIS data.", "allowed_tools": ["gis.probe"],
        }]),
        call("gis.probe", "child-probe"),
        ModelResponse(content=ANSWER_PREFIX + "Inspection completed."),
        ModelResponse(content=ANSWER_PREFIX + "Delegated inspection completed."),
    )
    response = client.post("/api/v1/messages", json={"message": "Delegate a GIS inspection and report its result."})
    assert response.is_success, response.text
    data = response.json()
    assert data["result"]["status"] == "SUCCESS"
    parent = app.store.get_run(data["run"]["id"])
    children = app.store.list_child_runs(parent.id)
    assert len(children) == 1 and len(executions) == 1
    child = children[0]
    assert parent.status is child.status is RunStatus.COMPLETED
    assert child.task_id == parent.task_id
    assert app.store.get_task(parent.task_id).status is TaskStatus.SUCCEEDED
    assert app.store.latest_checkpoint(child.id) is not None
    assert app.store.latest_checkpoint(parent.id) is not None


@pytest.mark.parametrize("delete_conversation", [False, True])
def test_deletion_cleans_run_records_but_preserves_files(session, tmp_path, delete_conversation):
    app, client, _ = session
    app.model_adapter = Sequence(ModelResponse(content=ANSWER_PREFIX + "done"))
    run = client.post("/api/v1/messages", json={"message": "Produce output."}).json()["run"]
    run_id, task_id, conversation_id = run["id"], run["task_id"], run["conversation_id"]
    user_id = app.store.user_id_for_run(run_id)
    path = tmp_path / "result.csv"
    path.write_text("count\n42\n", encoding="utf-8")
    dataset = Dataset(name="result", kind=DatasetKind.TABLE, path=str(path), format="csv",
                      created_by_run_id=run_id, owner_user_id=user_id, metadata={"rows": 1})
    artifact = Artifact(name="result", kind=ArtifactKind.TABLE, path=str(path), dataset_id=dataset.id,
                        run_id=run_id, owner_user_id=user_id)
    app.store.save_dataset(dataset)
    app.store.save_artifact(artifact)
    # An older database may still contain retired planning and working-memory tables.
    with app.store.transaction() as db:
        assert db.execute("SELECT 1 FROM sqlite_master WHERE name='planning_sessions'").fetchone() is None
        db.execute("CREATE TABLE planning_sessions (conversation_id TEXT)")
        db.execute("INSERT INTO planning_sessions VALUES (?)", (conversation_id,))
        db.execute("CREATE TABLE working_memories (task_id TEXT, conversation_id TEXT)")
        db.execute("INSERT INTO working_memories VALUES (?,?)", (task_id, conversation_id))
    if delete_conversation:
        response = client.delete(f"/api/v1/conversations/{conversation_id}")
    else:
        response = client.request("DELETE", "/api/v1/runs", json={"run_ids": [run_id, run_id]})
        assert response.json()["deleted"] == [run_id]
    assert response.is_success, response.text
    assert app.store.get_run(run_id) is None and app.store.get_task(task_id) is None
    assert not app.store.list_events(run_id) and app.store.latest_checkpoint(run_id) is None
    assert app.store.get_dataset_for_user(dataset.id, user_id) == dataset.model_copy(update={"created_by_run_id": None})
    assert app.store.get_artifact_for_user(artifact.id, user_id) == artifact.model_copy(update={"run_id": None})
    assert path.read_text(encoding="utf-8") == "count\n42\n"
    with app.store.transaction() as db:
        assert db.execute("SELECT COUNT(*) FROM planning_sessions").fetchone()[0] == int(not delete_conversation)
        assert db.execute("SELECT COUNT(*) FROM working_memories").fetchone()[0] == 0
