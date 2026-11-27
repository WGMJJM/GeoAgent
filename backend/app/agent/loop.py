"""GeoAgent 唯一的模型决策与工具观察循环。"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from collections.abc import Awaitable, Callable, Iterable
from contextlib import aclosing
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from app.auth.policy import ToolDiscoveryContext
from app.config import Settings
from app.core.models import (
    AgentRequest,
    AgentResult,
    AgentResultStatus,
    Checkpoint,
    CompletionReview,
    Run,
    RunStatus,
    TokenUsage,
    ToolCall,
    ToolError,
    ToolExecutionStatus,
    ToolResult,
    ToolStatus,
    new_id,
)
from app.core.tokens import estimate_tokens
from app.execution.tools import (
    TOOL_SEARCH_DEFINITION,
    DynamicToolProvider,
    ToolCatalog,
    ToolExecutor,
    ToolProviderError,
    ToolRegistry,
    validate_arguments,
)
from app.memory.user_memory import REMEMBER_TOOL, UserMemoryService
from app.models import ModelAdapter, ModelRequest, ModelResponse, effective_input_budget
from app.observability import EventType, TraceRecorder
from app.run.checkpoints import RunCheckpointCodec
from app.run.lifecycle import persist_result, run_status_for_result
from app.run.recovery import retry_after, transient_error
from app.state import StateStore

from .completion_review import (
    CRITICAL_REVIEW_PROMPT,
    FEEDBACK_PREFIX,
    REVIEW_PROMPT,
    CompletionReviewer,
    CompletionReviewError,
    review_feedback_message,
)
from .context import (
    ANSWER_PREFIX,
    LEGACY_REPLY_FEEDBACK_PREFIX,
    ContextBuilder,
    active_tool_references,
    compact_model_input,
    model_input_tokens,
    prepare_model_messages,
    tool_visibility,
    tool_visibility_message,
    unread_tool_result_ids,
)
from .delegation import DELEGATE_TOOL
from .skills import add_skill_content, parse_skill_request, skill_messages
from .tasks import TASK_FEEDBACK_PREFIX, parse_task_association

ASK_USER_TOOL = {
    "type": "function",
    "function": {
        "name": "agent.ask_user",
        "description": "在关键参数或资源无法安全确认时，向用户提出一个具体问题。",
        "parameters": {
            "type": "object",
            "properties": {"question": {"type": "string", "minLength": 1, "pattern": "\\S"}},
            "required": ["question"],
            "additionalProperties": False,
        },
    },
}

logger = logging.getLogger(__name__)

SEARCH_HISTORY_TOOL = {
    "type": "function",
    "function": {
        "name": "conversation.search_history",
        "description": "按需在当前对话的原始消息中检索相关历史；仅返回同一对话消息。",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "minLength": 1},
                "limit": {"type": "integer", "minimum": 1, "maximum": 10},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
}

READ_TOOL_RESULT_TOOL = {
    "type": "function",
    "function": {
        "name": "conversation.read_tool_result",
        "description": "按会话执行索引中的精确 Run ID 和 Tool Call ID 读取一条历史工具原始结果；仅在索引与最终回复不足以完成当前目标时使用。",
        "parameters": {
            "type": "object",
            "properties": {
                "run_id": {"type": "string", "minLength": 1},
                "tool_call_id": {"type": "string", "minLength": 1},
            },
            "required": ["run_id", "tool_call_id"],
            "additionalProperties": False,
        },
    },
}

@dataclass(slots=True)
class LoopPreparedRequest:
    """统一模型循环运行时的不可变请求绑定。"""

    request: AgentRequest
    run: Run


class AgentLoop:
    def __init__(
        self,
        store: StateStore,
        registry: ToolRegistry,
        executor: ToolExecutor,
        trace: TraceRecorder,
        settings: Settings,
        model_provider: Callable[[str | None], ModelAdapter | None],
        services_factory: Callable[[str | None], dict[str, Any]],
        *,
        context_services: dict[str, Any],
        tool_providers: tuple[DynamicToolProvider, ...] = (),
        metrics=None,
        recovery=None,
    ) -> None:
        self.store = store
        self.registry = registry
        self.executor = executor
        self.catalog = ToolCatalog(
            registry,
            executor.policy.is_discoverable,
            providers=tool_providers,
            regex_results=settings.tool_search_regex_results,
            chinese_bm25_results=settings.tool_search_chinese_results,
            english_bm25_results=settings.tool_search_english_results,
        )
        self.policy = executor.policy
        self.mcp = context_services.get("mcp")
        self.trace = trace
        self.settings = settings
        self.model_provider = model_provider
        self.services_factory = services_factory
        self.metrics = metrics
        self.recovery = recovery
        self.user_memory = context_services.get("user_memory") or UserMemoryService(store, model_input_tokens=settings.model_input_tokens)
        self.context = ContextBuilder(
            store,
            profile_service=context_services.get("profile"),
            user_memory=self.user_memory,
            conversation_memory=context_services["conversation_memory"],
            recent_tool_results=settings.conversation_tool_index_limit,
            task_context_limit=settings.task_context_limit,
            skills=context_services.get("skills"),
        )
        self.model_adapter: ModelAdapter | None = None
        self.delegation = None
        self.completion_reviewer = CompletionReviewer(store, settings)

    async def prepare_request(
        self,
        request: AgentRequest,
        *,
        metadata: dict[str, object] | None = None,
    ) -> LoopPreparedRequest:
        """先建立 Run，主模型明确目标归属后再关联 Task，不增加前置 Gate。"""

        run = Run(
            conversation_id=request.conversation_id,
            agent_id="agent-loop",
            status=RunStatus.RUNNING,
            started_at=datetime.now(UTC),
            metadata={
                "request_id": request.request_id,
                "original_request": request.user_input,
                "model_profile": request.model_profile,
                "reasoning_effort": request.reasoning_effort,
                "original_request_message_id": self.context.conversation_memory.latest_user_message_id(request.conversation_id, user_id=request.user_id),
                "protocol_version": 1,
                **(metadata or {}),
            },
        )
        self.store.save_run(run)
        return LoopPreparedRequest(request=request, run=run)

    def prepare_resume(self, request: AgentRequest, run: Run) -> LoopPreparedRequest:
        return LoopPreparedRequest(request=request, run=run)

    def prepare_child_request(self, request: AgentRequest, child: Run) -> LoopPreparedRequest:
        run = child.model_copy(update={"status": RunStatus.RUNNING, "started_at": datetime.now(UTC)})
        self.store.save_run(run)
        self._save_checkpoint(request, run, [], None, "child_prepared", set(), [], pending_tool_calls=[])
        return LoopPreparedRequest(request=request, run=run)

    async def run(
        self,
        request: AgentRequest,
        *,
        prepared: LoopPreparedRequest,
        resume_from: Checkpoint | None = None,
        continuation: dict[str, object] | None = None,
        on_model_delta: Callable[[str, TokenUsage], Awaitable[None]] | None = None,
    ) -> AgentResult:
        # 调度器已写入本段执行期限；不能用 prepare 时的旧对象覆盖它。
        run = self.store.get_run(prepared.run.id) or prepared.run
        if not run.parent_run_id and not run.task_id and (request.related_task_id or run.metadata.get("retry_of")):
            try:
                run = self.store.associate_task(
                    run.id, relation=request.task_relation or "continue", task_id=request.related_task_id,
                    source_run_id=None if request.related_task_id else run.metadata["retry_of"], user_id=request.user_id,
                )
            except (KeyError, ValueError, PermissionError) as exc:
                run = run.model_copy(update={"metadata": {**run.metadata, "task_association_error": str(exc)}})
                self.store.save_run(run)
                return await self._finish(run, request=request, result=AgentResult(
                    agent_id=run.agent_id, status=AgentResultStatus.BLOCKED, summary=str(exc),
                    error="TASK_ASSOCIATION_BLOCKED", trace_id=run.id,
                ))
        model = self.model_provider(request.model_profile)
        if model is None:
            return await self._finish(
                run,
                request=request,
                result=AgentResult(
                    agent_id=run.agent_id,
                    status=AgentResultStatus.FAILED,
                    summary="尚未配置可用模型，当前请求未执行。",
                    error="MODEL_NOT_CONFIGURED",
                    trace_id=run.id,
                ),
            )

        messages, cursor_id = self._initial_messages(request, resume_from, run, continuation, count_tokens=model.count_tokens)
        protocol = [item for item in messages if item.get("role") in {"user", "assistant", "tool"}]
        if resume_from is None:
            history_count = len(protocol) - 1
        else:
            history_count = run.metadata.get("conversation_history_count")
            if history_count is None:
                matches = [
                    index for index, item in enumerate(protocol)
                    if item.get("role") == "user" and item.get("content") == run.metadata.get("original_request")
                ]
                history_count = matches[-1] if matches else 0
        start_message_id = run.metadata.get("original_request_message_id")
        if resume_from is not None and not run.parent_run_id and isinstance(start_message_id, str):
            messages, history_count = self._refresh_conversation_prefix(
                messages, request, run, history_count, start_message_id, count_tokens=model.count_tokens,
            )
        if run.metadata.get("conversation_history_count") != history_count:
            run = run.model_copy(update={"metadata": {**run.metadata, "conversation_history_count": history_count}})
            self.store.save_run(run)
        if resume_from is not None:
            activated_names = self._restore_activated_names(resume_from, request, run)
            discovered_names = list(resume_from.state.get("discovered_tool_names", sorted(activated_names)))
            used_names = set(resume_from.state.get("used_tool_names", []))
        elif run.parent_run_id:
            activated_names, discovered_names, used_names = set(), [], set()
        else:
            discovered_names, previously_used = self.store.get_conversation_tool_state(
                request.conversation_id,
                user_id=request.user_id,
            )
            for name in previously_used:
                _remember_tools(discovered_names, [name])
            services = self._execution_services(request, run)
            runtime_context = self._discovery_context(request, services, run)
            activated_names = self._available_activations(set(previously_used), runtime_context)
            used_names = set()
        compacted_ids = set(resume_from.state.get("compacted_tool_call_ids", [])) if resume_from else set()
        summarized_ids = set(resume_from.state.get("summarized_tool_call_ids", [])) if resume_from else set()
        context_compaction = dict(resume_from.state.get("context_compaction", {})) if resume_from else {}
        consumed_read_ids = set(context_compaction.get("consumed_read_ids", []))
        pending_approvals = self._pending_approvals(resume_from)
        tool_call_count = run.tool_call_count
        saved_pending = resume_from.state.get("pending_tool_calls", []) if resume_from else []
        resume_pending = [tuple(item) for item in saved_pending if isinstance(item, list) and len(item) == 6]
        resume_answer = resume_from.state.get("pending_answer") if resume_from else None
        saved_recovery = resume_from.state.get("recovery") or {} if resume_from else {}
        resume_model = bool(resume_from and (resume_from.phase in {"model_pending", "context_compacting", "context_compacted"} or
                            saved_recovery.get("scope") == "model" and
                            str(saved_recovery.get("operation_id", "")).startswith("model:")))
        empty_response_retries = resume_from.state.get("empty_response_retries", 0) if resume_from else 0

        if pending_approvals:
            if isinstance(continuation, dict) and continuation.get("type") == "user_input":
                self._save_checkpoint(
                    request,
                    run,
                    messages,
                    cursor_id,
                    "waiting_approval",
                    activated_names,
                    pending_approvals,
                )
                first = pending_approvals[0]
                return await self._finish(
                    run,
                    request=request,
                    result=AgentResult(
                        agent_id=run.agent_id,
                        status=AgentResultStatus.BLOCKED,
                        summary=f"已记录补充信息；工具 {first.get('tool_name', '')} 仍在等待审批。",
                        error="APPROVAL_REQUIRED",
                        needs_input={"approval_id": first.get("approval_id"), "tool": first.get("tool_name")},
                        trace_id=run.id,
                    ),
                )
            resumed = await self._resume_approval(
                request,
                run,
                messages,
                cursor_id,
                activated_names,
                pending_approvals,
                continuation,
            )
            if resumed is not None:
                return resumed

        remaining_turns = max(0, self.settings.max_agent_turns - run.turn_count)
        for turn in range(remaining_turns + bool(resume_pending or resume_answer or resume_model)):
            current = self.store.get_run(run.id) or run
            if not resume_pending and not resume_answer and not resume_model and current.turn_count >= self.settings.max_agent_turns:
                break
            services = self._execution_services(request, run)
            runtime_context = self._discovery_context(request, services, run)
            tools, cards, activated_names = self._tool_context(runtime_context, discovered_names, activated_names, count_tokens=model.count_tokens)
            model_tools = tools if tool_call_count < self.settings.max_tool_calls else []
            model_cards = cards if tool_call_count < self.settings.max_tool_calls else []
            capabilities = self.mcp.capabilities(runtime_context) if self.mcp is not None and model_tools else []
            current = self.store.get_run(run.id) or run
            current = current.model_copy(update={"status": RunStatus.RUNNING, "turn_count": current.turn_count + (not resume_pending and not resume_answer and not resume_model)})
            self.store.save_run(current)
            restoring_answer = resume_answer is not None
            response = ModelResponse(content=resume_answer) if restoring_answer else None
            streamed_answer = False
            answer_declared = False
            model_messages = prepare_model_messages(messages, model_tools, model_cards, capabilities)
            try:
                previous_compacted_ids = set(compacted_ids)
                previous_summarized_ids = set(summarized_ids)
                can_read_results = not current.parent_run_id and any(
                    item["function"]["name"] == "conversation.read_tool_result" for item in model_tools
                )
                stored_result_ids = self.store.list_tool_result_ids(current.id) if can_read_results else set()
                input_budget = effective_input_budget(self.settings.model_input_tokens, model, self.settings.max_tokens)
                active_references = self._active_tool_references(messages, pending_approvals, request)
                view_options = {
                    "run_id": current.id,
                    "compacted_ids": compacted_ids,
                    "summarized_ids": summarized_ids,
                    "preview_tokens": self.settings.tool_result_preview_tokens,
                    "stored_result_ids": stored_result_ids,
                    "count_tokens": model.count_tokens,
                    "protected_recent_batches": self.settings.protected_recent_tool_batches,
                    "consumed_read_ids": consumed_read_ids,
                    "active_references": active_references,
                }
                model_messages = compact_model_input(
                    model_messages, **view_options,
                )
                if not resume_pending and not restoring_answer:
                    history_changed = False
                    soft_limit = int(input_budget * self.settings.context_compaction_trigger_ratio)
                    target_tokens = int(input_budget * self.settings.context_compaction_target_ratio)
                    input_tokens_before_compaction = model_input_tokens(model_messages, model_tools, model.count_tokens)
                    protocol = [item for item in messages if item.get("role") in {"user", "assistant", "tool"}]
                    fingerprint = hashlib.sha256(json.dumps(
                        {"protocol": protocol[history_count:], "stored_results": sorted(stored_result_ids)},
                        ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                    ).encode("utf-8")).hexdigest()
                    pending_compaction = (
                        context_compaction.get("last_attempt_fingerprint") == fingerprint
                        and context_compaction.get("tool_batch_applied") is False
                    )
                    if pending_compaction or (input_tokens_before_compaction >= soft_limit and context_compaction.get("last_attempt_fingerprint") != fingerprint):
                        if not pending_compaction:
                            # 摘要 await 前保存意图；只有尚未完成单批的事件可以断点续做。
                            context_compaction.update(last_attempt_fingerprint=fingerprint, tool_batch_applied=False)
                            self._save_checkpoint(
                                request, current, messages, cursor_id, "context_compacting", activated_names,
                                pending_approvals, discovered_names=discovered_names, used_names=used_names,
                                compacted_ids=compacted_ids, summarized_ids=summarized_ids,
                                context_compaction=context_compaction,
                            )
                        start_message_id = current.metadata.get("original_request_message_id")
                        if not current.parent_run_id:
                            await self.user_memory.update(
                                request, current, model, event_id=f"compaction:{current.id}:{fingerprint}", mode="compaction",
                            )
                            current = self.store.get_run(current.id) or current
                        if not current.parent_run_id and isinstance(start_message_id, str):
                            while True:
                                memory_before = self.context.conversation_memory.get(
                                    request.conversation_id, request.user_id
                                ) if request.user_id else None
                                cursor_before = memory_before.summarized_through_message_id if memory_before else None
                                changed = await self.context.conversation_memory.compact_history_before(
                                    request,
                                    model,
                                    start_message_id,
                                    recent_tokens=self.settings.summary_recent_tokens,
                                )
                                memory_after = self.context.conversation_memory.get(
                                    request.conversation_id, request.user_id
                                ) if request.user_id else None
                                cursor_after = memory_after.summarized_through_message_id if memory_after else None
                                if not changed or cursor_after == cursor_before:
                                    break
                                messages, history_count = self._refresh_conversation_prefix(
                                    messages, request, current, history_count, start_message_id, count_tokens=model.count_tokens,
                                )
                                history_changed = True
                                current = current.model_copy(update={
                                    "metadata": {**current.metadata, "conversation_history_count": history_count}
                                })
                                self.store.save_run(current)
                                model_messages = compact_model_input(
                                    prepare_model_messages(messages, model_tools, model_cards, capabilities),
                                    **view_options,
                                )
                                compacted_tokens = model_input_tokens(model_messages, model_tools, model.count_tokens)
                                logger.info(
                                    "conversation_context_compacted conversation_id=%s run_id=%s "
                                    "input_before=%s input_after=%s soft_limit=%s cursor_before=%s cursor_after=%s",
                                    request.conversation_id,
                                    current.id,
                                    input_tokens_before_compaction,
                                    compacted_tokens,
                                    soft_limit,
                                    cursor_before,
                                    cursor_after,
                                )
                        # 历史阶段结束后只调用一次批量压缩；内部冻结候选，最多 ceil(N * 20%)。
                        model_messages = compact_model_input(
                            prepare_model_messages(messages, model_tools, model_cards, capabilities),
                            compact=True, batch_ratio=self.settings.tool_compaction_batch_ratio,
                            definitions=model_tools, target_tokens=target_tokens, **view_options,
                        )
                        context_compaction["tool_batch_applied"] = True
                    if history_changed or compacted_ids != previous_compacted_ids or summarized_ids != previous_summarized_ids or context_compaction:
                        self._save_checkpoint(
                            request, current, messages, cursor_id, "context_compacted", activated_names,
                            pending_approvals, discovered_names=discovered_names, used_names=used_names,
                            compacted_ids=compacted_ids, summarized_ids=summarized_ids,
                            context_compaction=context_compaction,
                        )
                    local_input_tokens = model_input_tokens(model_messages, model_tools, model.count_tokens)
                    if local_input_tokens > input_budget:
                        return await self._finish(
                            current, request=request,
                            result=AgentResult(
                                agent_id=current.agent_id,
                                status=AgentResultStatus.BLOCKED,
                                summary="本轮输入经安全摘要和单批压缩后仍超过模型上下文预算，未继续调用模型；当前请求、受保护结果及工具协议未被删除。",
                                error="BUDGET_EXCEEDED",
                                trace_id=current.id,
                            ),
                        )
                    if self.settings.task_anchor_enabled:
                        anchored = self.context.with_task_anchor(model_messages, request, current, count_tokens=model.count_tokens)
                        if anchored is not model_messages:
                            anchored_tokens = model_input_tokens(anchored, model_tools, model.count_tokens)
                            if anchored_tokens <= input_budget:
                                model_messages, local_input_tokens = anchored, anchored_tokens
                    model_request = ModelRequest(
                        messages=model_messages,
                        tools=model_tools,
                        max_tokens=self.settings.max_tokens,
                        reasoning_effort=request.reasoning_effort,
                    )
                    await self.trace.emit(current.id, EventType.MODEL_RESPONSE_STARTED, "正在思考",
                                          agent_id=current.agent_id, payload={"turn": current.turn_count})
                    self._save_checkpoint(request, current, messages, cursor_id, "model_pending", activated_names,
                                          pending_approvals, discovered_names=discovered_names, used_names=used_names)
                    response, streamed_answer = await self._request_model(
                        current, model, model_request, local_input_tokens, on_model_delta,
                        can_stream_answer=not self._requires_completion_review(current),
                    )
                    if fresh_reads := unread_tool_result_ids(messages, consumed_read_ids):
                        consumed_read_ids.update(fresh_reads)
                        context_compaction["consumed_read_ids"] = sorted(consumed_read_ids)
                        self._save_checkpoint(
                            request, current, messages, cursor_id, "model_response", activated_names,
                            pending_approvals, context_compaction=context_compaction,
                        )
                    resume_model = False
            except Exception:
                return await self._finish(
                    current,
                    request=request,
                    result=AgentResult(
                        agent_id=current.agent_id,
                        status=AgentResultStatus.FAILED,
                        summary="模型服务请求失败；本轮没有执行未确认的操作。",
                        error="MODEL_UNAVAILABLE",
                        trace_id=current.id,
                    ),
                )

            if response is not None:
                local_output_tokens = model.count_tokens(response.content)
                if response.tool_calls:
                    local_output_tokens += model.count_tokens(json.dumps(response.tool_calls, ensure_ascii=False, separators=(",", ":")))
                if not restoring_answer:
                    current = await self._record_model_usage(current, response, local_input_tokens, local_output_tokens)
                resume_answer = None
                answer_declared = response.content.startswith(ANSWER_PREFIX)
                if answer_declared and response.tool_calls:
                    return await self._finish(current, request=request, result=AgentResult(
                        agent_id=current.agent_id, status=AgentResultStatus.FAILED,
                        summary="模型在声明回答后又提出工具调用，本轮已停止；这些工具没有执行。",
                        error="MODEL_PROTOCOL_ERROR", trace_id=current.id,
                    ))
                response = response.model_copy(update={"content": response.content.removeprefix(ANSWER_PREFIX)})

            if response is not None and not answer_declared:
                association = None
                association_error = None
                try:
                    association = parse_task_association(response.content)
                    if association is not None:
                        if response.tool_calls:
                            raise ValueError("任务关联必须独占本轮响应，附带工具不会执行")
                        current = self.store.associate_task(
                            current.id, relation=association.relation, task_id=association.task_id,
                            source_run_id=association.source_run_id, user_id=request.user_id,
                        )
                        current = current.model_copy(update={"metadata": {key: value for key, value in current.metadata.items() if key != "task_association_error"}})
                        self.store.save_run(current)
                        self.context.refresh_state(messages, request, current)
                except (KeyError, ValueError, PermissionError) as exc:
                    association_error = str(exc)
                    current = current.model_copy(update={"metadata": {**current.metadata, "task_association_error": association_error}})
                    self.store.save_run(current)
                if association is not None or association_error is not None:
                    messages[:] = [item for item in messages if not str(item.get("content", "")).startswith(TASK_FEEDBACK_PREFIX)]
                    messages.append({"role": "system", "content": TASK_FEEDBACK_PREFIX + json.dumps(
                        {"error": association_error, "task_id": current.task_id,
                         "instruction": "根据更新后的状态继续；关联被拒绝时先澄清或解释，不新建任务绕过限制。"}, ensure_ascii=False)})
                    self._save_checkpoint(request, current, messages, cursor_id, "task_associated", activated_names,
                                          pending_approvals, discovered_names=discovered_names, used_names=used_names)
                    await self.trace.emit(current.id, EventType.DECISION_MADE, "已更新任务关联" if association_error is None else "任务关联需要澄清",
                                          agent_id=current.agent_id, payload={"scope": "task_association", "task_id": current.task_id, "error": association_error})
                    continue

            if response is not None and not answer_declared and self.context.skills is not None and self.context.skills.entries:
                try:
                    skill_request = parse_skill_request(response.content)
                    if skill_request is not None and response.tool_calls:
                        raise ValueError("技能读取请求不能与业务工具调用混在同一条消息中。")
                except ValueError as exc:
                    return await self._finish(current, request=request, result=AgentResult(
                        agent_id=current.agent_id, status=AgentResultStatus.FAILED,
                        summary=f"模型返回了无效的技能控制请求：{exc}",
                        error="MODEL_PROTOCOL_ERROR", trace_id=current.id,
                    ))
                if skill_request is not None:
                    await self.trace.emit(
                        current.id, EventType.SKILL_READING, f"正在读取技能：{skill_request.name}",
                        agent_id=current.agent_id, payload={"skill": skill_request.name, "path": skill_request.path},
                    )
                    try:
                        payload = await asyncio.to_thread(self.context.skills.read, skill_request.name, skill_request.path)
                        status = "SUCCESS"
                    except (KeyError, OSError, UnicodeError, ValueError) as exc:
                        payload = {"name": skill_request.name, "path": skill_request.path, "error": str(exc)}
                        status = "FAILED"
                    add_skill_content(messages, payload)
                    self._save_checkpoint(
                        request, current, messages, cursor_id, "skill_read", activated_names,
                        pending_approvals, discovered_names=discovered_names, used_names=used_names,
                    )
                    await self.trace.emit(
                        current.id, EventType.SKILL_READ,
                        "技能读取完成" if status == "SUCCESS" else "技能读取失败，原因已返回模型",
                        agent_id=current.agent_id,
                        payload={"skill": skill_request.name, "path": skill_request.path, "status": status},
                    )
                    continue

            if response is None or response.tool_calls:
                restoring_batch = bool(resume_pending)
                if restoring_batch:
                    pending, resume_pending = resume_pending, []
                else:
                    assistant_calls, pending = _decode_tool_calls(response.tool_calls, current.id)
                    messages.append(
                        {
                            "role": "assistant",
                            "content": response.content or "",
                            "tool_calls": assistant_calls,
                        }
                    )
                if pending:
                    tool_names = list(dict.fromkeys(item[1] for item in pending))
                    await self.trace.emit(
                        current.id,
                        EventType.TOOL_PREPARING,
                        f"正在准备 {len(pending)} 个工具调用",
                        payload={"tools": tool_names, "tool_count": len(pending)},
                        agent_id=current.agent_id,
                    )
                ask_question: str | None = None
                delegate_wait: ToolResult | None = None
                execution_uncertain = False
                searches = []
                next_activations: set[str] | None = None
                permitted_this_batch = frozenset(activated_names)
                if restoring_batch and resume_from:
                    permitted_this_batch = frozenset(resume_from.state.get("batch_activated_names", activated_names))
                    saved_next = resume_from.state.get("batch_next_activations")
                    next_activations = set(saved_next) if isinstance(saved_next, list) else None
                available_names_this_batch = self._available_tool_names(
                    self._discovery_context(request, self._execution_services(request, current), current),
                    permitted_this_batch,
                )
                mixed_delegation = len(pending) > 1 and any(item[1] == "agent.delegate" for item in pending)
                for index, (provider_call_id, name, arguments, decode_error, persisted_id, counted) in enumerate(pending):
                    within_budget = counted or tool_call_count < self.settings.max_tool_calls
                    if not within_budget:
                        result = _blocked_result(
                            persisted_id,
                            "BUDGET_EXCEEDED",
                            "已达到本次运行的工具调用上限。",
                        )
                    elif not counted:
                        tool_call_count += 1
                        latest = self.store.get_run(current.id) or current
                        current = latest.model_copy(update={"tool_call_count": tool_call_count})
                        self.store.save_run(current)
                        pending[index] = (provider_call_id, name, arguments, decode_error, persisted_id, True)

                    # 模型已提出的原子调用先保存；恢复用原 ID 读取结果，禁止重新询问模型制造新副作用。
                    self._save_checkpoint(request, current, messages, cursor_id, "tool_pending", activated_names,
                                          pending_approvals, pending_tool_calls=pending[index:],
                                          batch_activated_names=permitted_this_batch, batch_next_activations=next_activations,
                                          discovered_names=discovered_names, used_names=used_names)

                    if not within_budget:
                        pass
                    elif current.metadata.get("task_association_error") and name not in {"agent.ask_user", "memory.remember", "conversation.search_history", "conversation.read_tool_result"}:
                        result = _blocked_result(persisted_id, "TASK_ASSOCIATION_BLOCKED", "任务关联尚未解决，请先澄清，不能执行新操作。")
                    elif mixed_delegation:
                        result = _failed_result(persisted_id, "DELEGATION_MIXED_BATCH", "agent.delegate 必须独占一个模型工具批次。")
                    elif decode_error:
                        result = ToolResult(
                            call_id=persisted_id,
                            status=ToolStatus.FAILED,
                            error=ToolError(code="INVALID_TOOL_ARGUMENTS", message=decode_error),
                        )
                    elif name == "memory.remember":
                        problem = validate_arguments(arguments, REMEMBER_TOOL["function"]["parameters"])
                        if current.parent_run_id or name not in {item["function"]["name"] for item in self._tool_definitions(runtime_context)}:
                            result = _blocked_result(persisted_id, "MEMORY_NOT_AVAILABLE", "当前运行不能更新用户长期记忆。")
                        elif problem:
                            result = _failed_result(persisted_id, "INVALID_TOOL_ARGUMENTS", problem)
                        else:
                            output = await self.user_memory.update(
                                request, current, model,
                                event_id=f"explicit:{persisted_id}", mode="explicit",
                            )
                            current = self.store.get_run(current.id) or current
                            if output["status"] in {"updated", "unchanged"}:
                                result = ToolResult(call_id=persisted_id, status=ToolStatus.SUCCESS, output=output)
                            else:
                                result = _failed_result(persisted_id, "MEMORY_UPDATE_UNCONFIRMED", output["message"])
                    elif name == "agent.delegate":
                        if current.parent_run_id:
                            result = _blocked_result(persisted_id, "SUBAGENT_DELEGATION_FORBIDDEN", "子 Agent 不能再次委派。")
                        elif self.delegation is None:
                            result = _failed_result(persisted_id, "DELEGATION_UNAVAILABLE", "委派调度器未配置。")
                        else:
                            current = self._ensure_task(current, request)
                            result = await self.delegation.execute(arguments, request=request, parent=current,
                                                                   call_id=persisted_id, continuation=continuation)
                            if result.error and result.error.code in {"WAITING_USER", "APPROVAL_REQUIRED"}:
                                delegate_wait = result
                            elif isinstance(result.output, dict) and "delegation_id" in result.output:
                                latest = self.store.get_run(current.id) or current
                                current = latest.model_copy(update={"metadata": {**latest.metadata, "last_delegation_status": result.output["status"],
                                                                                 "delegation_dataset_ids": result.datasets,
                                                                                 "delegation_artifact_ids": result.artifacts}})
                                self.store.save_run(current)
                    elif name == "agent.ask_user":
                        problem = validate_arguments(arguments, ASK_USER_TOOL["function"]["parameters"])
                        if problem:
                            result = ToolResult(call_id=persisted_id, status=ToolStatus.FAILED, error=ToolError(code="INVALID_TOOL_ARGUMENTS", message=problem))
                        else:
                            ask_question = str(arguments["question"]).strip()
                            result = ToolResult(call_id=persisted_id, status=ToolStatus.BLOCKED, output={"waiting_for_user": True, "question": ask_question})
                    elif name == "tool.search":
                        current = self._ensure_task(current, request)
                        await self.trace.emit(
                            current.id,
                            EventType.TOOL_STARTED,
                            "正在检索可用工具",
                            payload={"tool": name},
                            agent_id=current.agent_id,
                        )
                        problem = validate_arguments(arguments, TOOL_SEARCH_DEFINITION["function"]["parameters"])
                        if problem:
                            result = _failed_result(persisted_id, "INVALID_TOOL_ARGUMENTS", problem)
                        else:
                            search_services = self._execution_services(request, current)
                            search_context = self._discovery_context(request, search_services, current)
                            try:
                                query = arguments["query"].strip().casefold()
                                cached_name = next((name for name in discovered_names if name.casefold() == query), None)
                                if "english_query" not in arguments and cached_name in self._available_activations(set(discovered_names), search_context):
                                    already_callable = cached_name in {item["function"]["name"] for item in model_tools}
                                    search_output = {"tools": [self.catalog.card(cached_name).public()], "source": "conversation_cache", "already_callable": already_callable}
                                    if already_callable:
                                        search_output["message"] = "该工具在本轮已提供完整 Schema，可直接按 Schema 调用，无需再次搜索。"
                                    searches.append({"call_id": persisted_id, "source": "conversation_cache", "already_callable": already_callable, "tools": [cached_name]})
                                else:
                                    search_output = self.catalog.tool_search(arguments, search_context)
                                    searches.append({"call_id": persisted_id, "source": "catalog", "tools": [item["name"] for item in search_output["tools"]]})
                            except ToolProviderError as exc:
                                result = _failed_result(persisted_id, "TOOL_DISCOVERY_FAILED", str(exc))
                            except ValueError as exc:
                                result = _failed_result(persisted_id, "INVALID_TOOL_ARGUMENTS", str(exc))
                            else:
                                result = ToolResult(call_id=persisted_id, status=ToolStatus.SUCCESS, output=search_output)
                                # 本批次多个检索取并集；只在下一轮启用，不覆盖前一次结果。
                                if next_activations is None:
                                    next_activations = set()
                                next_activations.update(item["name"] for item in search_output["tools"])
                                _remember_tools(discovered_names, reversed([item["name"] for item in search_output["tools"]]))
                        await self.trace.emit(
                            current.id,
                            EventType.TOOL_COMPLETED if result.status is ToolStatus.SUCCESS else EventType.TOOL_FAILED,
                            "工具检索完成" if result.status is ToolStatus.SUCCESS else "工具检索失败",
                            payload={"tool": name, "status": result.status.value},
                            agent_id=current.agent_id,
                        )
                    elif name == "conversation.search_history":
                        await self.trace.emit(
                            current.id,
                            EventType.TOOL_STARTED,
                            "正在检索会话历史",
                            payload={"tool": name},
                            agent_id=current.agent_id,
                        )
                        problem = validate_arguments(arguments, SEARCH_HISTORY_TOOL["function"]["parameters"])
                        if current.parent_run_id:
                            result = _blocked_result(persisted_id, "SUBAGENT_HISTORY_FORBIDDEN", "子任务不能读取主会话历史。")
                        elif problem:
                            result = ToolResult(call_id=persisted_id, status=ToolStatus.FAILED, error=ToolError(code="INVALID_TOOL_ARGUMENTS", message=problem))
                        else:
                            limit = int(arguments.get("limit", 5))
                            found = self.context.conversation_memory.search_history(
                                request.conversation_id,
                                request.user_id,
                                arguments["query"],
                                limit=limit,
                            )
                            result = ToolResult(
                                call_id=persisted_id,
                                status=ToolStatus.SUCCESS,
                                output=[{"message_id": item.id, "role": item.role, "content": item.content[:3000],
                                         "run_id": source.id if (source := self.store.run_for_message(item)) else None,
                                         "task_id": source.task_id if source is not None else None} for item in found],
                            )
                        await self.trace.emit(
                            current.id,
                            EventType.TOOL_COMPLETED if result.status is ToolStatus.SUCCESS else EventType.TOOL_FAILED,
                            "会话历史检索完成" if result.status is ToolStatus.SUCCESS else "会话历史检索失败",
                            payload={"tool": name, "status": result.status.value},
                            agent_id=current.agent_id,
                        )
                    elif name == "conversation.read_tool_result":
                        await self.trace.emit(
                            current.id,
                            EventType.TOOL_STARTED,
                            "正在读取历史工具结果",
                            payload={"tool": name},
                            agent_id=current.agent_id,
                        )
                        problem = validate_arguments(arguments, READ_TOOL_RESULT_TOOL["function"]["parameters"])
                        source_run = self.store.get_run(str(arguments.get("run_id") or ""))
                        record = self.store.get_tool_call_record(str(arguments.get("tool_call_id") or ""))
                        source_visible = bool(
                            source_run
                            and (
                                self.store.run_belongs_to_user(source_run.id, request.user_id)
                                if request.user_id
                                else True
                            )
                        )
                        cached_read = self.store.get_tool_call_record(persisted_id)
                        if current.parent_run_id:
                            result = _blocked_result(persisted_id, "SUBAGENT_HISTORY_FORBIDDEN", "子任务不能读取主会话工具结果。")
                        elif problem:
                            result = _failed_result(persisted_id, "INVALID_TOOL_ARGUMENTS", problem)
                        elif (
                            source_run is None
                            or source_run.conversation_id != request.conversation_id
                            or not source_visible
                            or record is None
                            or record[0].run_id != source_run.id
                            or record[1] is None
                        ):
                            result = _failed_result(persisted_id, "TOOL_RESULT_NOT_FOUND", "当前会话中不存在该工具结果。")
                        elif cached_read is not None and cached_read[0].run_id == current.id and cached_read[0].arguments == arguments and cached_read[1] is not None:
                            result = cached_read[1]
                        else:
                            source_call, source_result = record
                            result = ToolResult(
                                call_id=persisted_id,
                                status=ToolStatus.SUCCESS,
                                output={
                                    "source_run_id": source_run.id,
                                    "tool_call": source_call.model_dump(mode="json"),
                                    "tool_result": source_result.model_dump(mode="json"),
                                },
                            )
                        await self.trace.emit(
                            current.id,
                            EventType.TOOL_COMPLETED if result.status is ToolStatus.SUCCESS else EventType.TOOL_FAILED,
                            "历史工具结果读取完成" if result.status is ToolStatus.SUCCESS else "历史工具结果读取失败",
                            payload={"tool": name, "status": result.status.value},
                            agent_id=current.agent_id,
                        )
                    else:
                        current = self._ensure_task(current, request)
                        try:
                            registered = self.registry.get(name)
                        except KeyError:
                            result = _failed_result(persisted_id, "UNKNOWN_TOOL", f"未注册工具：{name}")
                        else:
                            if self.registry.is_deferred(name) and name not in permitted_this_batch:
                                result = _blocked_result(
                                    persisted_id,
                                    "DEFERRED_TOOL_NOT_ACTIVE",
                                    "该延迟工具未在当前 Run 中激活，请先使用 tool.search。",
                                )
                            elif name not in available_names_this_batch:
                                result = _blocked_result(
                                    persisted_id,
                                    "TOOL_NOT_AVAILABLE",
                                    "当前用户权限或运行环境不允许使用该工具。",
                                )
                            else:
                                if self.registry.is_deferred(name):
                                    used_names.add(name)
                                    _remember_tools(discovered_names, [name])
                                problem = validate_arguments(arguments, registered.metadata.input_schema)
                                if problem:
                                    result = _failed_result(persisted_id, "INVALID_TOOL_ARGUMENTS", problem)
                                else:
                                    execution_services = self._execution_services(request, current)
                                    execution_services["count_tokens"] = model.count_tokens
                                    execution_context = self._discovery_context(request, execution_services, current)
                                    allowed_now = self._available_tool_names(execution_context, permitted_this_batch)
                                    call = ToolCall(id=persisted_id, name=name, arguments=arguments, run_id=current.id, agent_id=current.agent_id)
                                    result = await self.executor.execute(
                                        call,
                                        agent_id=current.agent_id,
                                        services=execution_services,
                                        active_tool_names=allowed_now,
                                        discovery_context=execution_context,
                                    )
                                    current = self.store.get_run(current.id) or current
                                    tool_call_count = current.tool_call_count
                                    if result.error and result.error.code == "APPROVAL_REQUIRED":
                                        approval_id = result.error.details.get("approval_id")
                                        if approval_id:
                                            approval = {
                                                "approval_id": str(approval_id),
                                                "run_id": current.id,
                                                "provider_call_id": provider_call_id,
                                                "call_id": persisted_id,
                                                "tool_name": name,
                                                "arguments": arguments,
                                            }
                                            pending_approvals.append(approval)
                    if name not in {"agent.ask_user", "tool.search", "conversation.search_history", "agent.delegate"}:
                        approval_waiting = result.error is not None and result.error.code == "APPROVAL_REQUIRED" and result.error.details.get("approval_id")
                        if not approval_waiting and self.store.get_tool_call(persisted_id) is None:
                            self.store.save_tool_call(ToolCall(id=persisted_id, name=name, arguments=arguments, run_id=current.id), result)
                    _replace_tool_observation(messages, provider_call_id, _tool_observation(result))
                    remaining = pending[index:] if delegate_wait else pending[index + 1:]
                    self._save_checkpoint(request, current, messages, cursor_id, "tool_observation", activated_names,
                                          pending_approvals, pending_tool_calls=remaining,
                                          batch_activated_names=permitted_this_batch, batch_next_activations=next_activations,
                                          discovered_names=discovered_names, used_names=used_names)
                    if result.error and result.error.code == "SIDE_EFFECT_UNCERTAIN":
                        execution_uncertain = True
                        break
                if not remaining:
                    # 新检索候选先获得一次完整 Schema 选择机会；批次结束后仅续留已调用工具。
                    _, _, activated_names = self._tool_context(runtime_context, discovered_names, used_names | (next_activations or set()), count_tokens=model.count_tokens)
                self._save_checkpoint(
                    request,
                    current,
                    messages,
                    cursor_id,
                    "tool_observation",
                    activated_names,
                    pending_approvals,
                    pending_tool_calls=remaining,
                    discovered_names=discovered_names,
                    used_names=used_names,
                    batch_activated_names=permitted_this_batch if remaining else None,
                    batch_next_activations=next_activations if remaining else None,
                )
                await self.trace.emit(
                    current.id,
                    EventType.DECISION_MADE,
                    "模型提出工具动作，执行结果已作为观察返回",
                    payload={"action": "tool_call", "tool_count": len(pending), "tool_visibility": tool_visibility(model_tools, model_cards), "searches": searches},
                    agent_id=current.agent_id,
                )
                if delegate_wait is not None:
                    details = delegate_wait.error.details
                    return await self._finish(current, request=request, result=AgentResult(
                        agent_id=current.agent_id, task_id=(self.store.get_run(current.id) or current).task_id,
                        status=AgentResultStatus.BLOCKED, summary=delegate_wait.error.message,
                        error=delegate_wait.error.code, needs_input=details, trace_id=current.id))
                if execution_uncertain:
                    return await self._finish(current, request=request, result=AgentResult(
                        agent_id=current.agent_id, status=AgentResultStatus.FAILED,
                        summary="工具清理未完成，副作用无法确认；运行已停止，需要人工处理。",
                        error="SIDE_EFFECT_UNCERTAIN", trace_id=current.id))
                if ask_question:
                    return await self._wait_for_user(current, request, ask_question)
                if pending_approvals:
                    first = pending_approvals[0]
                    return await self._finish(
                        current,
                        request=request,
                        result=AgentResult(
                            agent_id=current.agent_id,
                            status=AgentResultStatus.BLOCKED,
                            summary=f"工具 {first['tool_name']} 等待审批后才能继续。",
                            error="APPROVAL_REQUIRED",
                            needs_input={"approval_id": first["approval_id"], "tool": first["tool_name"]},
                            trace_id=current.id,
                        ),
                    )
                continue

            if not response.content.strip():
                empty_response_retries += 1
                self._save_checkpoint(
                    request, current, messages, cursor_id, "model_response_empty", activated_names,
                    pending_approvals, discovered_names=discovered_names, used_names=used_names,
                    empty_response_retries=empty_response_retries,
                )
                await self.trace.emit(
                    current.id, EventType.DECISION_MADE, "正在生成回复",
                    agent_id=current.agent_id,
                    payload={"scope": "model_response", "error": "MODEL_EMPTY_RESPONSE", "attempt": empty_response_retries},
                )
                if empty_response_retries <= self.settings.max_empty_response_retries:
                    continue
                return await self._finish(current, request=request, result=AgentResult(
                    agent_id=current.agent_id, status=AgentResultStatus.FAILED,
                    summary="模型未返回有效回复，本轮已停止；已完成的操作不会自动重复。",
                    error="MODEL_EMPTY_RESPONSE", trace_id=current.id,
                ))
            answer = response.content
            review = None
            if self._requires_completion_review(current):
                if not restoring_answer:
                    messages.append({"role": "assistant", "content": answer})
                self._save_checkpoint(
                    request, current, messages, cursor_id, "completion_review", activated_names,
                    pending_approvals, discovered_names=discovered_names, used_names=used_names, pending_answer=answer,
                )
                try:
                    review = await self._review_answer(request, current, model, model_messages, answer, on_model_delta)
                except CompletionReviewError as exc:
                    current = self.store.get_run(current.id) or current
                    await self.trace.emit(
                        current.id, EventType.VERIFICATION_FAILED, "完整性检查报告待修正，尚未发布答复",
                        agent_id=current.agent_id,
                        payload={"scope": "completion_review", "error": exc.code, "detail": str(exc), "report": exc.report},
                    )
                    messages[:] = [item for item in messages if not (
                        item.get("role") == "system" and str(item.get("content", "")).startswith(FEEDBACK_PREFIX)
                    )]
                    messages.append(review_feedback_message({
                        "error": exc.code, "detail": str(exc),
                    }))
                    self._save_checkpoint(
                        request, current, messages, cursor_id, "completion_review_invalid", activated_names,
                        pending_approvals, discovered_names=discovered_names, used_names=used_names,
                    )
                    continue
                except Exception as exc:
                    current = self.store.get_run(current.id) or current
                    await self.trace.emit(
                        current.id, EventType.VERIFICATION_FAILED, "完整性检查未完成，当前结果不标记为全部完成",
                        agent_id=current.agent_id,
                        payload={"scope": "completion_review", "error": type(exc).__name__},
                    )
                    return await self._finish(current, request=request, result=AgentResult(
                        agent_id=current.agent_id, status=AgentResultStatus.FAILED,
                        summary="暂时无法提供已确认的完整答复，请稍后重试。已执行的操作不会自动重复。",
                        error="COMPLETION_REVIEW_UNAVAILABLE", trace_id=current.id,
                    ))
                current = self.store.get_run(current.id) or current
                current = current.model_copy(update={"metadata": {**current.metadata, "completion_review": review.model_dump(mode="json")}})
                self.store.save_run(current)
                messages[:] = [item for item in messages if not (
                    item.get("role") == "system" and str(item.get("content", "")).startswith(FEEDBACK_PREFIX)
                )]
                if review.decision != "accept":
                    messages.append(review_feedback_message(review.model_dump(mode="json")))
                self._save_checkpoint(
                    request, current, messages, cursor_id, "completion_reviewed", activated_names,
                    pending_approvals, discovered_names=discovered_names, used_names=used_names,
                )
                await self.trace.emit(
                    current.id, EventType.DECISION_MADE if review.decision == "accept" else EventType.VERIFICATION_FAILED,
                    "完整性核对通过" if review.decision == "accept" else "发现未完成事项，继续补充" if review.decision == "continue" else review.feedback,
                    agent_id=current.agent_id,
                    payload={"scope": "completion_review", "review": review.model_dump(mode="json")},
                )
                if review.decision == "continue":
                    continue
                if review.decision == "need_user":
                    return await self._wait_for_user(current, request, review.feedback)
                if review.decision == "partial":
                    return await self._finish(current, request=request, result=self._review_partial(current, review))
            references = list({(reference.kind, reference.id): reference.model_dump(mode="json")
                               for item in review.items for reference in item.evidence_refs
                               if reference.kind != "context"}.values()) if review else []
            if on_model_delta is not None:
                await on_model_delta("" if streamed_answer else answer, current.token_usage or TokenUsage())
            return await self._finish(
                current,
                request=request,
                result=AgentResult(
                    agent_id=current.agent_id,
                    status=AgentResultStatus.SUCCESS,
                    summary=answer,
                    datasets=list(dict.fromkeys(ref["id"] for ref in references if ref["kind"] == "dataset")),
                    artifacts=list(dict.fromkeys(ref["id"] for ref in references if ref["kind"] == "artifact")),
                    evidence=references,
                    trace_id=current.id,
                ),
            )

        current = self.store.get_run(run.id) or run
        report = current.metadata.get("completion_review")
        if report and report["decision"] == "continue":
            return await self._finish(current, request=request, result=self._review_partial(
                current, CompletionReview.model_validate(report), budget_exceeded=True,
            ))
        return await self._finish(
            current,
            request=request,
            result=AgentResult(
                agent_id=current.agent_id,
                status=AgentResultStatus.BLOCKED,
                summary="已达到本次运行的模型决策轮数上限，运行已停止。",
                error="BUDGET_EXCEEDED",
                trace_id=current.id,
            ),
        )

    def _requires_completion_review(self, run: Run) -> bool:
        """仅显式声明为资料检索的工具免执行审核；旧工具及内部控制动作维持原边界。"""
        if not self.settings.completion_review_enabled or run.tool_call_count == 0:
            return False
        records = self.store.list_tool_call_states(run.id)
        exempt_attempts = 0
        for _, name, status, attempt in records:
            if status is ToolExecutionStatus.RUNNING:
                return True
            if name == "memory.remember" or (name in self.registry.names() and not self.registry.get(name).metadata.requires_completion_review):
                exempt_attempts += attempt
        return run.tool_call_count > exempt_attempts

    async def _wait_for_user(self, run: Run, request: AgentRequest, question: str) -> AgentResult:
        return await self._finish(run, request=request, result=AgentResult(
            agent_id=run.agent_id, status=AgentResultStatus.BLOCKED,
            summary=question, error="WAITING_USER", needs_input={"question": question}, trace_id=run.id,
        ))

    async def _record_model_usage(self, run: Run, response: ModelResponse, input_tokens: int, output_tokens: int) -> Run:
        reported = response.input_tokens is not None and response.output_tokens is not None
        updates = self.store.add_run_token_usage(run.id, TokenUsage(
            local_input_tokens=input_tokens, local_output_tokens=output_tokens,
            reported_input_tokens=response.input_tokens if reported else 0,
            reported_output_tokens=response.output_tokens if reported else 0,
            model_calls=1, reported_calls=int(reported),
        ))
        for measured_run in updates:
            await self.trace.emit(
                measured_run.id, EventType.TOKEN_USAGE_UPDATED, "模型累计用量已更新",
                agent_id=measured_run.agent_id,
                payload={"token_usage": measured_run.token_usage.model_dump(mode="json")},
            )
        return updates[0]

    async def _request_model(self, run, model, prepared, input_tokens, on_model_delta,
                             *, can_stream_answer: bool, operation_id: str | None = None,
                             timeout_seconds: float | None = None):
        """只重试本轮请求；已发布正文的流不重放，半截工具调用不执行。"""
        if self.recovery is not None:
            state = self.recovery.begin(run.id, "model", operation_id or f"model:{run.turn_count}")
            if state.get("published_text"):
                raise RuntimeError("已发布正文的请求不能自动重放")
            if state.get("status") == "failed" and not await self.recovery.schedule(
                run.id, retryable=state.get("retryable", False), error_code=state.get("error_code", "MODEL_UNAVAILABLE"),
            ):
                raise RuntimeError("本轮模型请求没有剩余恢复额度")
        while True:
            if self.recovery is not None:
                await self.recovery.wait(run.id)
            persisted = (self.store.get_run(run.id) or run).token_usage or TokenUsage()
            parts, prefix = [], ""
            output_tokens = 0
            answer_started, prefix_pending, streamed = False, True, False

            def live_usage():
                return persisted.model_copy(update={
                    "local_input_tokens": persisted.local_input_tokens + input_tokens,
                    "local_output_tokens": persisted.local_output_tokens + output_tokens,
                    "model_calls": persisted.model_calls + 1,
                })

            try:
                if on_model_delta is not None:
                    await on_model_delta("", live_usage())
                async with asyncio.timeout(timeout_seconds), aclosing(model.stream(prepared)) as stream:
                    async for chunk in stream:
                        if chunk.content:
                            parts.append(chunk.content)
                            output_tokens += model.count_tokens(chunk.content)
                            published = ""
                            if can_stream_answer and not chunk.tool_calls:
                                if answer_started:
                                    published = chunk.content
                                elif prefix_pending:
                                    prefix += chunk.content
                                    if prefix.startswith(ANSWER_PREFIX):
                                        answer_started, prefix_pending = True, False
                                        published = prefix.removeprefix(ANSWER_PREFIX)
                                        prefix = ""
                                    elif not ANSWER_PREFIX.startswith(prefix):
                                        prefix_pending = False
                                        prefix = ""
                            if on_model_delta is not None:
                                if published and not streamed and self.recovery is not None:
                                    self.recovery.published(run.id)
                                await on_model_delta(published, live_usage())
                                streamed = streamed or bool(published)
                        if chunk.done:
                            response = ModelResponse(content="".join(parts), tool_calls=chunk.tool_calls,
                                                     input_tokens=chunk.input_tokens, output_tokens=chunk.output_tokens,
                                                     model=chunk.model, finish_reason=chunk.finish_reason)
                            if self.recovery is not None and not streamed:
                                self.recovery.clear(run.id)
                            return response, streamed
                raise ValueError("模型流未返回结束片段。")
            except asyncio.CancelledError:
                await self._record_model_usage(run, ModelResponse(content="".join(parts)), input_tokens,
                                               model.count_tokens("".join(parts)))
                raise
            except Exception as exc:
                await self._record_model_usage(run, ModelResponse(content="".join(parts)), input_tokens,
                                               model.count_tokens("".join(parts)))
                if self.recovery is None or not await self.recovery.schedule(
                    run.id, retryable=not streamed and transient_error(exc), error_code=type(exc).__name__,
                    server_delay=retry_after(exc),
                ):
                    raise

    async def _review_answer(self, request, run, model, messages, answer, on_model_delta) -> CompletionReview:
        if self.settings.completion_review_model_profile:
            model = self.model_provider(self.settings.completion_review_model_profile)
            if model is None:
                raise ValueError("指定的审核模型未配置，不能改用主模型代替。")
        # 工具执行可能已关联 Task；审核与恢复都读取当前快照，不沿用执行前的候选状态。
        self.context.refresh_state(messages, request, run)
        completion = await self._review_stage(request, run, model, messages, answer, on_model_delta,
                                              prompt=REVIEW_PROMPT, state_key="review_state", operation_prefix="review:")
        if completion.decision != "accept":
            return completion
        checkpoint = self.store.latest_checkpoint(run.id)
        evidence_refs = checkpoint.state["review_state"]["evidence_refs"]
        critical = await self._review_stage(request, run, model, messages, answer, on_model_delta,
                                            prompt=CRITICAL_REVIEW_PROMPT, state_key="critical_review_state",
                                            operation_prefix="critical_review:", evidence_refs=evidence_refs)
        if critical.decision != "accept":
            return critical
        # 两关都通过才形成最终报告；保留首轮已核验交付引用，不向第二模型暴露通过结论。
        return completion.model_copy(update={"items": [*completion.items, *critical.items]})

    async def _review_stage(self, request, run, model, messages, answer, on_model_delta, *,
                            prompt, state_key, operation_prefix, evidence_refs=()) -> CompletionReview:
        prepared = self.completion_reviewer.prepare(request, run, model, messages, answer,
                                                    evidence_refs=evidence_refs, prompt=prompt)
        base = self.completion_reviewer.fingerprint(prepared)
        checkpoint = self.store.latest_checkpoint(run.id)
        state = checkpoint.state.get(state_key, {}) if checkpoint else {}
        previous = self.recovery.current(run.id) if self.recovery is not None else {}
        restoring = previous.get("scope") == "model" and str(previous.get("operation_id", "")).startswith(operation_prefix)
        if state.get("base") != base and not (state and restoring):
            state = {"base": base, "evidence_refs": list(evidence_refs), "evidence_rounds": 0}
        state["base"] = base
        while True:
            if state["evidence_refs"]:
                prepared = self.completion_reviewer.prepare(
                    request, run, model, messages, answer, evidence_refs=state["evidence_refs"], prompt=prompt,
                )
            fingerprint = self.completion_reviewer.fingerprint(prepared)
            if state.get("reviewed_fingerprint") == fingerprint:
                report = self.completion_reviewer.inspect(
                    ModelResponse(content=json.dumps(state["report"], ensure_ascii=False)), prepared, request, run,
                )
                return self._stop_unchanged_review(report) if report.decision == "continue" else report
            input_tokens = model_input_tokens(prepared.messages, [], model.count_tokens)
            previous = self.recovery.current(run.id) if self.recovery is not None else {}
            restoring = previous.get("scope") == "model" and str(previous.get("operation_id", "")).startswith(operation_prefix)
            run = self.store.get_run(run.id) or run
            review_budget = effective_input_budget(self.settings.model_input_tokens, model, self.settings.completion_review_max_tokens)
            if input_tokens > review_budget or run.turn_count >= self.settings.max_agent_turns and not restoring:
                raise ValueError("没有足够预算执行完整性检查，未发送模型请求。")
            run = run.model_copy(update={"turn_count": run.turn_count + (not restoring)})
            operation_id = previous["operation_id"] if restoring else f"{operation_prefix}{run.turn_count}"
            self.store.save_run(run)
            self._save_review_state(run.id, state, state_key)
            await self.trace.emit(run.id, EventType.VERIFICATION_STARTED, "正在核对完成情况",
                                  agent_id=run.agent_id, payload={"scope": "completion_review", "stage": operation_prefix.rstrip(":"),
                                  "model_profile": self.settings.completion_review_model_profile or request.model_profile,
                                  "reasoning_effort": prepared.reasoning_effort})
            response, _ = await self._request_model(
                run, model, prepared, input_tokens, on_model_delta, can_stream_answer=False,
                operation_id=operation_id, timeout_seconds=self.settings.completion_review_timeout_seconds,
            )
            measured_tokens = model.count_tokens(response.content)
            if response.tool_calls:
                measured_tokens += model.count_tokens(json.dumps(response.tool_calls, ensure_ascii=False, separators=(",", ":")))
            run = await self._record_model_usage(run, response, input_tokens, measured_tokens)
            report = self.completion_reviewer.inspect(response, prepared, request, run)
            state.update(reviewed_fingerprint=fingerprint, report=report.model_dump(mode="json"))
            self._save_review_state(run.id, state, state_key)
            if not report.needed_evidence:
                return report
            runtime = json.loads(prepared.messages[-1]["content"])["runtime"]
            included = {(kind, item["id"]) for kind, key in (
                ("tool_call", "tool_calls"), ("dataset", "datasets"), ("artifact", "artifacts"),
            ) for item in runtime[key] if item["body_included"]
                and not (item.get("observation") or {}).get("output_truncated")}
            additional = [ref.model_dump(mode="json") for ref in report.needed_evidence
                          if (ref.kind, ref.id) not in included and ref.model_dump(mode="json") not in state["evidence_refs"]]
            if not additional or state["evidence_rounds"] >= self.settings.completion_review_max_evidence_rounds:
                return self._stop_unchanged_review(report)
            state["evidence_refs"].extend(additional)
            state["evidence_rounds"] += 1
            self._save_review_state(run.id, state, state_key)

    def _save_review_state(self, run_id, state, state_key):
        checkpoint = self.store.latest_checkpoint(run_id)
        if checkpoint is not None:
            self.store.save_checkpoint(checkpoint.model_copy(update={"state": {**checkpoint.state, state_key: state}}))

    @staticmethod
    def _stop_unchanged_review(report: CompletionReview) -> CompletionReview:
        return report.model_copy(update={
            "decision": "partial", "needed_evidence": [],
            "feedback": "现有证据仍不足以确认全部要求，已保留已完成的结果，本轮停止继续尝试。",
        })

    @staticmethod
    def _review_partial(run: Run, review: CompletionReview, *, budget_exceeded: bool = False) -> AgentResult:
        completed = [item.requirement + "：" + item.detail for item in review.items if item.status == "satisfied"]
        references = [reference.model_dump(mode="json") for item in review.items if item.status == "satisfied"
                      for reference in item.evidence_refs if reference.kind != "context"]
        sections = ["本轮尚未全部完成。", review.feedback]
        if completed:
            sections.append("已完成：" + "；".join(completed))
        sections.append("未完成或待确认：" + "；".join(review.unfinished))
        if budget_exceeded:
            sections.append("已达到本次运行的决策预算，停止补做。")
        return AgentResult(
            agent_id=run.agent_id, status=AgentResultStatus.PARTIAL, summary="\n\n".join(sections),
            findings=[item.model_dump(mode="json") for item in review.items],
            datasets=list(dict.fromkeys(ref["id"] for ref in references if ref["kind"] == "dataset")),
            artifacts=list(dict.fromkeys(ref["id"] for ref in references if ref["kind"] == "artifact")),
            evidence=references,
            warnings=review.unfinished, error="BUDGET_EXCEEDED" if budget_exceeded else "INCOMPLETE_REQUEST",
            trace_id=run.id,
        )

    def _tool_context(self, context: ToolDiscoveryContext, discovered_names: list[str], schema_names: set[str] | frozenset[str], *, count_tokens=estimate_tokens):
        """新候选和已调用工具可提供 Schema，其他发现记录仅提供卡片。"""
        definitions = self._tool_definitions(context)
        cards = []
        capabilities = self.mcp.capabilities(context) if self.mcp is not None else []
        if self._tool_context_tokens(definitions, cards, count_tokens, capabilities) > self.settings.tool_context_tokens:
            raise ValueError("工具上下文预算不足以容纳常驻工具定义。")
        available = self._available_activations(set(discovered_names), context)
        candidates = [name for name in reversed(discovered_names) if name in available][:self.settings.tool_context_max_cards]
        for name in candidates:
            metadata = self.registry.get(name).metadata
            definition = _tool_definition(name, metadata.description, metadata.input_schema)
            if name in schema_names and self._tool_context_tokens([*definitions, definition], cards, count_tokens, capabilities) <= self.settings.tool_context_tokens:
                definitions.append(definition)
            else:
                card = self.catalog.card(name).public()
                if self._tool_context_tokens(definitions, [*cards, card], count_tokens, capabilities) <= self.settings.tool_context_tokens:
                    cards.append(card)
        activated = {item["function"]["name"] for item in definitions if self.registry.is_deferred(item["function"]["name"])}
        return definitions, cards, activated

    @staticmethod
    def _tool_context_tokens(definitions, cards, count_tokens=estimate_tokens, capabilities=()) -> int:
        tokens = count_tokens(json.dumps(definitions, ensure_ascii=False, separators=(",", ":")))
        tokens += count_tokens(tool_visibility_message(definitions, cards, capabilities)["content"])
        return tokens

    def _tool_definitions(
        self,
        context: ToolDiscoveryContext | None = None,
        activated_names: set[str] | frozenset[str] = frozenset(),
    ) -> list[dict[str, Any]]:
        context = context or ToolDiscoveryContext()
        definitions = [TOOL_SEARCH_DEFINITION, ASK_USER_TOOL]
        if context.allowed_tool_names is None:
            definitions.append(SEARCH_HISTORY_TOOL)
            definitions.append(READ_TOOL_RESULT_TOOL)
            if "memory.write" in context.granted_scopes:
                definitions.append(REMEMBER_TOOL)
            if self.delegation is not None:
                definitions.append(DELEGATE_TOOL)
        available = self._available_tool_names(context, activated_names)
        for item in self.registry.definitions():
            if item.name not in available:
                continue
            definitions.append(_tool_definition(item.name, item.description, item.input_schema))
        return definitions

    def _discovery_context(self, request: AgentRequest, services: dict[str, Any], run: Run | None = None) -> ToolDiscoveryContext:
        context = self.policy.discovery_context(authenticated_user=bool(request.user_id), services=services)
        current = self.store.get_run(run.id) if run is not None else None
        parent = self.store.get_run(current.parent_run_id) if current is not None and current.parent_run_id else None
        return self.policy.restrict_to_run(context, current, parent)

    def _execution_services(self, request: AgentRequest, run: Run) -> dict[str, Any]:
        services = self.services_factory(request.user_id)
        if run.parent_run_id:
            services = dict(services)
            workspace = services.get("workspace")
            if hasattr(workspace, "for_run"):
                services["workspace"] = workspace.for_run(run.id)
            registry = services.get("registry")
            if hasattr(registry, "for_run"):
                services["registry"] = registry.for_run(request.dataset_ids, run.id)
        return services

    def _available_activations(
        self,
        activated_names: set[str] | frozenset[str],
        context: ToolDiscoveryContext,
    ) -> set[str]:
        available = set()
        for name in activated_names:
            if self.catalog.ensure_registered(name, context):
                available.add(name)
        return available

    def _available_tool_names(
        self,
        context: ToolDiscoveryContext,
        activated_names: set[str] | frozenset[str],
    ) -> frozenset[str]:
        names = set()
        for metadata in self.registry.definitions():
            if self.registry.is_deferred(metadata.name) and metadata.name not in activated_names:
                continue
            if self.policy.is_discoverable(metadata, context):
                names.add(metadata.name)
        return frozenset(names)

    def _restore_activated_names(self, checkpoint: Checkpoint | None, request: AgentRequest, run: Run | None = None) -> set[str]:
        if checkpoint is None:
            return set()
        raw = checkpoint.state.get("activated_tool_names")
        if not isinstance(raw, list):
            return set()
        services = self.services_factory(request.user_id)
        context = self._discovery_context(request, services, run)
        return self._available_activations({name for name in raw if isinstance(name, str)}, context)

    @staticmethod
    def _pending_approvals(checkpoint: Checkpoint | None) -> list[dict[str, Any]]:
        if checkpoint is None:
            return []
        raw = checkpoint.state.get("pending_approvals")
        if not isinstance(raw, list):
            return []
        return [item for item in raw if isinstance(item, dict)]

    async def _resume_approval(
        self,
        request: AgentRequest,
        run: Run,
        messages: list[dict[str, Any]],
        cursor_id: str | None,
        activated_names: set[str],
        pending_approvals: list[dict[str, Any]],
        continuation: dict[str, object] | None,
    ) -> AgentResult | None:
        if not isinstance(continuation, dict) or continuation.get("type") != "approval_result":
            first = pending_approvals[0]
            return await self._finish(
                run,
                request=request,
                result=AgentResult(
                    agent_id=run.agent_id,
                    status=AgentResultStatus.BLOCKED,
                    summary=f"工具 {first.get('tool_name', '')} 仍在等待审批。",
                    error="APPROVAL_REQUIRED",
                    needs_input={"approval_id": first.get("approval_id"), "tool": first.get("tool_name")},
                    trace_id=run.id,
                ),
            )

        approval_id = continuation.get("approval_id")
        index = next((i for i, item in enumerate(pending_approvals) if item.get("approval_id") == approval_id), None)
        if index is None:
            return await self._finish(
                run,
                request=request,
                result=AgentResult(
                    agent_id=run.agent_id,
                    status=AgentResultStatus.FAILED,
                    summary="审批恢复上下文与当前运行不匹配，工具没有执行。",
                    error="APPROVAL_MISMATCH",
                    trace_id=run.id,
                ),
            )
        pending = pending_approvals.pop(index)
        if pending.get("run_id") != run.id:
            return await self._finish(
                run,
                request=request,
                result=AgentResult(agent_id=run.agent_id, status=AgentResultStatus.FAILED, summary="审批绑定的运行不匹配。", error="APPROVAL_MISMATCH", trace_id=run.id),
            )

        call_id = pending.get("call_id")
        provider_call_id = pending.get("provider_call_id")
        name = pending.get("tool_name")
        arguments = pending.get("arguments")
        if not isinstance(call_id, str) or not isinstance(provider_call_id, str) or not isinstance(name, str) or not isinstance(arguments, dict):
            return await self._finish(
                run,
                request=request,
                result=AgentResult(agent_id=run.agent_id, status=AgentResultStatus.FAILED, summary="审批保存的工具调用数据无效。", error="APPROVAL_MISMATCH", trace_id=run.id),
            )

        if continuation.get("approved") is True:
            services = self._execution_services(request, run)
            context = self._discovery_context(request, services, run)
            available = self._available_tool_names(context, activated_names)
            result = await self.executor.execute(
                ToolCall(id=call_id, name=name, arguments=arguments, run_id=run.id, agent_id=run.agent_id),
                agent_id=run.agent_id,
                services=services,
                approval_id=str(approval_id),
                active_tool_names=available,
                discovery_context=context,
            )
        elif continuation.get("approved") is False:
            result = _blocked_result(call_id, "APPROVAL_DENIED", "用户拒绝了此工具操作；工具没有执行。")
            if run.parent_run_id:
                self.store.save_tool_call(ToolCall(id=call_id, name=name, arguments=arguments, run_id=run.id), result)
        else:
            return await self._finish(
                run,
                request=request,
                result=AgentResult(agent_id=run.agent_id, status=AgentResultStatus.FAILED, summary="审批结果无效，工具没有执行。", error="APPROVAL_MISMATCH", trace_id=run.id),
            )

        _replace_tool_observation(messages, provider_call_id, _tool_observation(result))
        if pending_approvals:
            self._save_checkpoint(request, run, messages, cursor_id, "waiting_approval", activated_names, pending_approvals)
            first = pending_approvals[0]
            return await self._finish(
                run,
                request=request,
                result=AgentResult(
                    agent_id=run.agent_id,
                    status=AgentResultStatus.BLOCKED,
                    summary=f"工具 {first.get('tool_name', '')} 仍在等待审批。",
                    error="APPROVAL_REQUIRED",
                    needs_input={"approval_id": first.get("approval_id"), "tool": first.get("tool_name")},
                    trace_id=run.id,
                ),
            )
        self._save_checkpoint(request, run, messages, cursor_id, "approval_resolved", activated_names, [])
        return None

    def _active_tool_references(self, messages, pending_approvals, request: AgentRequest) -> set[str]:
        """仅沿已知未完成调用的参数扩展真实 Dataset 来源，不预测未来决策。"""
        references = active_tool_references(messages, [item.get("arguments", {}) for item in pending_approvals])
        pending = list(references)
        visited = set()
        while pending:
            identifier = pending.pop()
            if identifier in visited:
                continue
            visited.add(identifier)
            dataset = self.context._dataset(identifier, request)
            if dataset is not None:
                references.add(dataset.path)
                references.update(dataset.source_dataset_ids)
                pending.extend(dataset.source_dataset_ids)
        return references

    def _initial_messages(
        self,
        request: AgentRequest,
        checkpoint: Checkpoint | None,
        run: Run,
        continuation: dict[str, object] | None,
        *, count_tokens: Callable[[str], int] = estimate_tokens,
    ) -> tuple[list[dict[str, Any]], str | None]:
        if checkpoint is None:
            return self.context.build(request, run=run, count_tokens=count_tokens), self.context.conversation_memory.latest_user_message_id(request.conversation_id, user_id=request.user_id)

        state = checkpoint.state
        saved = state.get("protocol_messages")
        protocol = [dict(item) for item in saved if isinstance(item, dict)] if isinstance(saved, list) else []
        cursor_id = state.get("message_cursor_id") if isinstance(state.get("message_cursor_id"), str) else None
        if isinstance(continuation, dict) and continuation.get("type") == "user_input":
            content = continuation.get("content")
            if isinstance(content, str) and content.strip():
                protocol.append({"role": "user", "content": content.strip()})
        if not protocol:
            return self.context.build(request, run=run, count_tokens=count_tokens), self.context.conversation_memory.latest_user_message_id(request.conversation_id, user_id=request.user_id)
        built = self.context.build(request, run=run, protocol_messages=protocol, append_request=False, count_tokens=count_tokens)
        built.extend(skill_messages(state.get("skill_messages", [])))
        for feedback in state.get("protocol_feedback", []):
            content = feedback["content"]
            if content.startswith(LEGACY_REPLY_FEEDBACK_PREFIX):
                continue
            if content.startswith(FEEDBACK_PREFIX):
                feedback = review_feedback_message(json.loads(content.split("\n", 1)[1]))
            built.append(feedback)
        return built, cursor_id

    def _refresh_conversation_prefix(
        self,
        messages: list[dict[str, Any]],
        request: AgentRequest,
        run: Run,
        history_count: int,
        start_message_id: str,
        *, count_tokens: Callable[[str], int] = estimate_tokens,
    ) -> tuple[list[dict[str, Any]], int]:
        """用最新摘要重组旧会话前缀，当前 Run 的原始工具协议保持不变。"""

        _, persisted = self.context.conversation_memory.load_context(
            request.conversation_id,
            user_id=request.user_id,
        )
        start = next((index for index, item in enumerate(persisted) if item.id == start_message_id), None)
        if start is None:
            return messages, history_count
        history = [{"role": item.role, "content": item.content} for item in persisted[:start]]
        prefix = self.context.build(request, run=run, protocol_messages=history, append_request=False, count_tokens=count_tokens)
        protocol = [item for item in messages if item.get("role") in {"user", "assistant", "tool"}]
        feedback = [item for item in messages if item.get("role") == "system"
                    and str(item.get("content", "")).startswith((FEEDBACK_PREFIX, TASK_FEEDBACK_PREFIX))]
        return prefix + protocol[history_count:] + skill_messages(messages) + feedback, len(history)

    def _save_checkpoint(
        self,
        request: AgentRequest,
        run: Run,
        messages: list[dict[str, Any]],
        cursor_id: str | None,
        phase: str,
        activated_names: set[str] | frozenset[str],
        pending_approvals: list[dict[str, Any]],
        *,
        pending_tool_calls=None,
        batch_activated_names=None,
        batch_next_activations=None,
        discovered_names=None,
        used_names=None,
        compacted_ids=None,
        summarized_ids=None,
        context_compaction=None,
        empty_response_retries: int | None = None,
        pending_answer: str | None = None,
    ) -> None:
        protocol_messages = [
            item
            for item in messages
            if item.get("role") in {"user", "assistant", "tool"}
        ]
        previous = self.store.latest_checkpoint(run.id)
        pending_tool_calls = pending_tool_calls if pending_tool_calls is not None else (previous.state.get("pending_tool_calls", []) if previous else [])
        resolved_discovered = discovered_names if discovered_names is not None else (previous.state.get("discovered_tool_names", previous.state.get("activated_tool_names", [])) if previous else [])
        resolved_used = sorted(used_names) if used_names is not None else (previous.state.get("used_tool_names", []) if previous else [])
        self.store.save_checkpoint(
            Checkpoint(
                run_id=run.id,
                phase=phase,
                state={
                    "schema_version": RunCheckpointCodec.CURRENT_VERSION,
                    "recovery": previous.state.get("recovery") if previous else None,
                    "review_state": (previous.state.get("review_state") or {}) if previous else {},
                    "critical_review_state": (previous.state.get("critical_review_state") or {}) if previous else {},
                    "pending_answer": pending_answer,
                    "request": request.model_dump(mode="json"),
                    "protocol_messages": protocol_messages,
                    "skill_messages": skill_messages(messages),
                    "protocol_feedback": [item for item in messages if item.get("role") == "system"
                                          and str(item.get("content", "")).startswith((FEEDBACK_PREFIX, TASK_FEEDBACK_PREFIX))],
                    "empty_response_retries": empty_response_retries if empty_response_retries is not None else (previous.state.get("empty_response_retries", 0) if previous else 0),
                    "message_cursor_id": cursor_id,
                    "activated_tool_names": sorted(activated_names),
                    "discovered_tool_names": resolved_discovered,
                    "used_tool_names": resolved_used,
                    "compacted_tool_call_ids": sorted(compacted_ids) if compacted_ids is not None else (previous.state.get("compacted_tool_call_ids", []) if previous else []),
                    "summarized_tool_call_ids": sorted(summarized_ids) if summarized_ids is not None else (previous.state.get("summarized_tool_call_ids", []) if previous else []),
                    "context_compaction": context_compaction if context_compaction is not None else (previous.state.get("context_compaction", {}) if previous else {}),
                    "conversation_history_count": run.metadata.get("conversation_history_count", 0),
                    "pending_approvals": pending_approvals,
                    "pending_tool_calls": pending_tool_calls,
                    "batch_activated_names": sorted(batch_activated_names if batch_activated_names is not None else activated_names),
                    "batch_next_activations": sorted(batch_next_activations) if batch_next_activations is not None else None,
                    "tool_call_count": run.tool_call_count,
                    "completion_review": run.metadata.get("completion_review"),
                },
            )
        )
        if not run.parent_run_id:
            used_set = set(resolved_used)
            ordered_used = [name for name in resolved_discovered if name in used_set]
            ordered_used.extend(name for name in resolved_used if name not in ordered_used)
            self.store.remember_conversation_tools(
                request.conversation_id,
                discovered_names=resolved_discovered,
                used_names=ordered_used,
            )

    def _ensure_task(self, run: Run, request: AgentRequest) -> Run:
        current = self.store.get_run(run.id) or run
        if current.task_id or current.parent_run_id or current.metadata.get("task_association_error") or current.status is RunStatus.CANCELLED:
            return current
        return self.store.associate_task(current.id, user_id=request.user_id)

    async def _finish(self, run: Run, result: AgentResult, *, request: AgentRequest) -> AgentResult:
        current = self.store.get_run(run.id) or run
        if current.status is RunStatus.CANCELLED:
            result = AgentResult(agent_id=current.agent_id, status=AgentResultStatus.CANCELLED,
                                 summary="运行已取消。", error="CANCELLED", trace_id=current.id)
        elif result.error != "WAITING_USER":
            current = self._ensure_task(current, request)
        if current.task_id:
            result = result.model_copy(update={"task_id": current.task_id})
        if not current.parent_run_id and result.status is AgentResultStatus.SUCCESS and current.metadata.get("last_delegation_status"):
            delegated_status = AgentResultStatus(current.metadata["last_delegation_status"])
            result = result.model_copy(update={"status": delegated_status,
                                               "error": "DELEGATION_FAILED" if delegated_status is AgentResultStatus.FAILED else "CANCELLED" if delegated_status is AgentResultStatus.CANCELLED else None,
                                               "datasets": current.metadata.get("delegation_dataset_ids", []),
                                               "artifacts": current.metadata.get("delegation_artifact_ids", [])})
        status = run_status_for_result(result.status, result.error)
        task = self.store.get_task(current.task_id) if current.task_id and not current.parent_run_id else None
        previous = self.store.latest_checkpoint(current.id)
        state = dict(previous.state) if previous is not None else {}
        state.update({"schema_version": RunCheckpointCodec.CURRENT_VERSION, "request": request.model_dump(mode="json"), "result": result.model_dump(mode="json")})
        phase = "waiting_user" if status is RunStatus.WAITING_USER else "waiting_approval" if status is RunStatus.WAITING_APPROVAL else "run_completed"
        persist_result(self.store, current, task, result, run_status=status,
                       checkpoint=Checkpoint(run_id=current.id, phase=phase, state=state))
        event_type = (
            EventType.RUN_COMPLETED
            if result.status in {AgentResultStatus.SUCCESS, AgentResultStatus.PARTIAL}
            else EventType.RUN_WAITING_USER
            if result.error == "WAITING_USER"
            else EventType.RUN_WAITING_APPROVAL
            if result.error == "APPROVAL_REQUIRED"
            else EventType.RUN_CANCELLED
            if result.status is AgentResultStatus.CANCELLED
            else EventType.RUN_FAILED
        )
        await self.trace.emit(current.id, event_type, result.summary, payload={"status": status.value, "error": result.error}, agent_id=current.agent_id)
        return result


def _decode_tool_calls(raw_calls: list[dict[str, Any]], run_id: str):
    messages: list[dict[str, Any]] = []
    decoded = []
    for raw in raw_calls:
        raw = raw if isinstance(raw, dict) else {}
        provider_id = str(raw.get("id") or new_id("provider_call"))
        function = raw.get("function") if isinstance(raw.get("function"), dict) else {}
        name = str(function.get("name") or "")
        raw_arguments = function.get("arguments", "{}")
        error = None
        try:
            if isinstance(raw_arguments, dict):
                arguments = raw_arguments
                protocol_arguments = json.dumps(raw_arguments, ensure_ascii=False)
            elif isinstance(raw_arguments, str):
                protocol_arguments = raw_arguments
                arguments = json.loads(raw_arguments)
            else:
                protocol_arguments = json.dumps(raw_arguments, ensure_ascii=False)
                arguments = json.loads(protocol_arguments)
            if not isinstance(arguments, dict):
                raise ValueError("工具参数必须是 JSON 对象")
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            arguments = {}
            protocol_arguments = raw_arguments if isinstance(raw_arguments, str) else json.dumps(raw_arguments, ensure_ascii=False)
            error = f"工具参数不是有效 JSON 对象：{exc}"
        persisted_id = f"{run_id}:{provider_id}"
        messages.append(
            {
                "id": provider_id,
                "type": "function",
                "function": {"name": name, "arguments": protocol_arguments},
            }
        )
        decoded.append((provider_id, name, arguments, error, persisted_id, False))
    return messages, decoded


def _remember_tools(discovered_names: list[str], names: Iterable[str]) -> None:
    for name in names:
        if name in discovered_names:
            discovered_names.remove(name)
        discovered_names.append(name)


def _tool_definition(name: str, description: str, schema: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {"name": name, "description": description, "parameters": schema},
    }


def _failed_result(call_id: str, code: str, message: str) -> ToolResult:
    return ToolResult(call_id=call_id, status=ToolStatus.FAILED, error=ToolError(code=code, message=message))


def _blocked_result(call_id: str, code: str, message: str) -> ToolResult:
    return ToolResult(call_id=call_id, status=ToolStatus.BLOCKED, error=ToolError(code=code, message=message))


def _replace_tool_observation(messages: list[dict[str, Any]], provider_call_id: str, content: str) -> None:
    for item in reversed(messages):
        if item.get("role") == "tool" and item.get("tool_call_id") == provider_call_id:
            item["content"] = content
            return
    messages.append({"role": "tool", "tool_call_id": provider_call_id, "content": content})


def _tool_observation(result: ToolResult) -> str:
    payload = {
        "call_id": result.call_id,
        "status": result.status.value,
        "output": result.output,
        "datasets": result.datasets,
        "artifacts": result.artifacts,
        "warnings": result.warnings,
        "error": result.error.model_dump(mode="json") if result.error else None,
    }
    return json.dumps(payload, ensure_ascii=False, default=str)


__all__ = ["AgentLoop", "LoopPreparedRequest"]
