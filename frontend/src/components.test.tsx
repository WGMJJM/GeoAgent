import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import type { ComponentProps } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ApprovalCard } from "./components/ApprovalCard";
import { api, ApprovalRequest, Event, MessageResponse, ReasoningEffort, Run, TokenUsage } from "./api";
import { MapViewer } from "./components/MapViewer";
import { RunPanel } from "./components/RunPanel";
import { App, CompletedRunSummary, LiveExecutionStatus, ProductChat } from "./App";
import { emptyDraft, readConversationDrafts, saveConversationDrafts } from "./conversationDrafts";

let notifyResize: () => void;
beforeEach(() => {
  sessionStorage.clear();
  vi.stubGlobal("ResizeObserver", class {
    constructor(callback: () => void) { notifyResize = callback; }
    observe() {} disconnect() {}
  });
});
afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

const approval: ApprovalRequest = { id: "approval-1", user_id: "user-1", conversation_id: "conv-1", task_id: "task-1", source_run_id: "run-1", tool_call_id: "call-1", tool_name: "vector.buffer", argument_fingerprint: "fingerprint", risk_level: "WRITE", argument_preview: { distance: "500m", path: "<已隐藏>" }, reason: "该操作将生成新的结果数据。", status: "PENDING", created_at: "2026-01-01T00:00:00Z" };

describe("运行累计 Token 用量", () => {
  const usage: TokenUsage = { local_input_tokens: 900, local_output_tokens: 100, reported_input_tokens: 1200, reported_output_tokens: 250, model_calls: 2, reported_calls: 2 };

  it("审核仅显示通用进度，不向用户透露内部审核反馈", () => {
    const event: Event = { id: "review", run_id: "run-1", event_type: "VerificationStarted", sequence: 1, timestamp: "2026-01-01T10:00:00Z", message: "正在核对完成情况", payload: { scope: "completion_review" } };
    const { container, rerender } = render(<LiveExecutionStatus phase="running" events={[event]} durationMs={1000} streaming tokenUsage={usage} />);
    expect(screen.getByText("正在处理")).toBeTruthy();
    expect(screen.queryByText("正在核对完成情况")).toBeNull();
    expect(screen.queryByText("正在思考")).toBeNull();
    expect(container.querySelector(".run-progress-spinner")).toBeTruthy();
    rerender(<LiveExecutionStatus phase="running" events={[event, { ...event, id: "repair", event_type: "VerificationFailed", message: "发现未完成事项，继续补充" }]} durationMs={2000} streaming tokenUsage={usage} />);
    expect(screen.getByText("正在处理")).toBeTruthy();
    expect(screen.queryByText("发现未完成事项，继续补充")).toBeNull();
    expect(container.querySelector(".run-progress-spinner")).toBeTruthy();
    rerender(<LiveExecutionStatus phase="running" events={[{ ...event, id: "protocol", event_type: "DecisionMade", message: "回复协议待修正，尚未发布答复", payload: { scope: "model_protocol" } }]} durationMs={3000} streaming tokenUsage={usage} />);
    expect(screen.getByText("正在处理")).toBeTruthy();
    expect(screen.queryByText("回复协议待修正，尚未发布答复")).toBeNull();
    expect(container.querySelector(".run-progress-spinner")).toBeTruthy();
  });

  it("完成摘要在工具调用数后以k显示输入和输出，不再显示总量", () => {
    const { container } = render(<CompletedRunSummary run={{ ...runRecord("COMPLETED"), tool_call_count: 9, token_usage: usage }} />);
    expect(screen.getByText("运行完成 · 9 次工具调用")).toBeTruthy();
    expect(screen.getByText("输入 1.20k · 输出 0.25k")).toBeTruthy();
    expect(screen.queryByText(/Token 1,450/)).toBeNull();
    expect(screen.queryByText(/本地估算/)).toBeNull();
    expect(container.querySelector(".run-summary-current .run-token-usage")?.getAttribute("title")).toContain("输入 1,200 tokens");
  });

  it("技能读取独立显示过程，不作为业务工具调用", () => {
    const reading: Event = { id: "skill", run_id: "run-1", event_type: "SkillReading", sequence: 1, timestamp: "2026-01-01T10:00:00Z", message: "正在读取技能：result-reporting", payload: { skill: "result-reporting" } };
    const { container, rerender } = render(<LiveExecutionStatus phase="running" events={[reading]} durationMs={1000} />);
    expect(screen.getByText("正在准备")).toBeTruthy();
    expect(screen.queryByText(/result-reporting/)).toBeNull();
    expect(container.querySelector(".run-progress-spinner")).toBeTruthy();
    expect(screen.queryByText(/正在执行/)).toBeNull();
    const completed: Event = { ...reading, id: "skill-read", sequence: 2, event_type: "SkillRead", message: "技能读取完成", payload: { status: "SUCCESS" } };
    rerender(<LiveExecutionStatus phase="running" events={[reading, completed]} durationMs={1100} />);
    expect(screen.getByText("正在处理")).toBeTruthy();
    expect(container.querySelector(".run-progress-spinner")).toBeNull();
  });

  it("实时更新使用累计快照，重复事件不重复累加，也不覆盖当前执行状态", () => {
    const progress: Event = { id: "progress", run_id: "run-1", event_type: "ToolStarted", sequence: 1, timestamp: "2026-01-01T10:00:00Z", message: "检查栅格", payload: {} };
    const measured: Event = { ...progress, id: "usage", event_type: "TokenUsageUpdated", sequence: 2, payload: { token_usage: usage } };
    const { rerender } = render(<LiveExecutionStatus phase="running" events={[progress]} durationMs={1000} tokenUsage={{ ...usage, reported_calls: 1 }} />);
    expect(screen.getByText("输入 0.90k · 输出 0.10k")).toBeTruthy();
    rerender(<LiveExecutionStatus phase="running" events={[progress, measured, measured]} durationMs={2000} />);
    expect(screen.getByText("输入 1.20k · 输出 0.25k")).toBeTruthy();
    expect(screen.getByText("正在处理")).toBeTruthy();
    expect(screen.queryByText(/检查栅格/)).toBeNull();
    expect(screen.queryByText(/模型累计用量已更新/)).toBeNull();
    const older: Event = { ...measured, id: "older", payload: { token_usage: { ...usage, model_calls: 1, reported_calls: 1, reported_input_tokens: 100 } } };
    rerender(<LiveExecutionStatus phase="running" events={[progress, measured, older]} durationMs={2000} />);
    expect(screen.getByText("输入 1.20k · 输出 0.25k")).toBeTruthy(); // 并行子运行事件晚到不能使计数倒退。
    rerender(<LiveExecutionStatus phase="running" events={[progress]} durationMs={0} />);
    expect(screen.queryByText(/输入 .*k · 输出/)).toBeNull();
  });

  it("实时 Token 连续追赶新目标，临时缺少快照时不消失", () => {
    vi.useFakeTimers();
    const progress: Event = { id: "progress", run_id: "run-1", event_type: "ToolStarted", sequence: 1, timestamp: "2026-01-01T10:00:00Z", message: "检查数据", payload: {} };
    const first = { ...usage, reported_calls: 1, local_input_tokens: 8_000, local_output_tokens: 1_000 };
    const { container, rerender } = render(<LiveExecutionStatus phase="running" events={[progress]} durationMs={1000} tokenUsage={first} smoothTokenUsage />);
    expect(container.querySelector(".run-token-usage")).toBeTruthy();
    act(() => vi.advanceTimersByTime(200));
    const before = container.querySelector(".run-token-usage")?.textContent;
    rerender(<LiveExecutionStatus phase="running" events={[progress]} durationMs={1200} tokenUsage={{ ...first, local_input_tokens: 10_000, local_output_tokens: 2_000 }} smoothTokenUsage />);
    act(() => vi.advanceTimersByTime(200));
    const after = container.querySelector(".run-token-usage")?.textContent;
    expect(after).not.toBe(before);
    rerender(<LiveExecutionStatus phase="running" events={[progress]} durationMs={1400} smoothTokenUsage />);
    expect(container.querySelector(".run-token-usage")).toBeTruthy();
  });
});

describe("统一聊天输入区", () => {
  const productChatProps = {
    message: "",
    setMessage: vi.fn(),
    busy: false,
    conversationReady: true,
    streamingReply: "",
    elapsedMs: 0,
    send: vi.fn(async () => undefined),
    cancel: vi.fn(async () => undefined),
    activeRunId: null,
    events: [],
    messages: [{ id: "message-1", role: "user" as const, content: "历史消息" }],
    onShowResult: vi.fn(),
    onShowRun: vi.fn(),
    replyToRunId: null,
    onReplyToRun: vi.fn(),
    datasets: [],
    selectedDatasetIds: [],
    onRemoveDataset: vi.fn(),
    uploadedFiles: [],
    uploading: false,
    onUpload: vi.fn(async () => undefined),
    onRemoveFile: vi.fn(),
    modelStatus: { configured: true, source: "test", default_profile: "qwen", profiles: [{ id: "qwen", label: "通义千问", provider: "openai-compatible", model: "qwen", timeout_seconds: 60, temperature: 0.2, reasoning_efforts: [], has_api_key: true, default: true }] },
    selectedModelProfile: "qwen",
    onModelChange: vi.fn(),
    selectedReasoningEffort: "" as const,
    onReasoningChange: vi.fn(),
    approvals: [],
    approvalBusyId: null,
    onApprove: vi.fn(async () => undefined),
    onDeny: vi.fn(async () => undefined),
  };

  it("只为声明支持的模型显示中文思考程度", () => {
    const onReasoningChange = vi.fn();
    const profile = { ...productChatProps.modelStatus.profiles[0], id: "deepseek-flash", label: "DeepSeek Flash", reasoning_efforts: ["low", "medium", "high", "xhigh", "max"] as ReasoningEffort[], default_reasoning_effort: "medium" as const };
    const { container } = render(<ProductChat {...productChatProps} modelStatus={{ ...productChatProps.modelStatus, default_profile: profile.id, profiles: [profile] }} selectedModelProfile={profile.id} selectedReasoningEffort="xhigh" onReasoningChange={onReasoningChange} />);
    const trigger = screen.getByRole("button", { name: "选择模型和思考程度：DeepSeek Flash 极高" });
    expect(screen.queryByRole("slider", { name: "选择思考程度" })).toBeNull();
    fireEvent.click(trigger);
    expect(container.querySelector('[data-icon="bolt"]')).toBeNull();
    const slider = screen.getByRole("slider", { name: "选择思考程度" });
    expect((slider as HTMLInputElement).value).toBe("3");
    expect(screen.getAllByText("极高")).toHaveLength(2);
    fireEvent.change(slider, { target: { value: "4" } });
    expect(onReasoningChange).toHaveBeenCalledWith("max");
  });

  it.each([
    { id: "juapi-gpt-6-luna", label: "GPT-6 Luna", model: "gpt-6-luna" },
    { id: "gpt-6.1-sol", label: "GPT-6.1 Sol", model: "gpt-6.1-sol" },
  ])("自动展示配置中的 $label，选择后使用其配置编号和中文思考程度", (model) => {
    const onModelChange = vi.fn();
    const additions = [
      { id: "juapi-gpt-6-luna", label: "GPT-6 Luna", model: "gpt-6-luna" },
      { id: "gpt-6.1-sol", label: "GPT-6.1 Sol", model: "gpt-6.1-sol" },
    ].map((item) => ({ ...productChatProps.modelStatus.profiles[0], ...item, default: false, has_api_key: false, reasoning_efforts: ["low", "medium", "high", "xhigh", "max"] as ReasoningEffort[], default_reasoning_effort: "medium" as const }));
    const props = { ...productChatProps, onModelChange, modelStatus: { ...productChatProps.modelStatus, profiles: [...productChatProps.modelStatus.profiles, ...additions] } };
    const { rerender } = render(<ProductChat {...props} />);
    fireEvent.click(screen.getByRole("button", { name: "选择模型和思考程度：通义千问" }));
    expect(screen.getByRole("option", { name: "GPT-6 Luna" })).toBeTruthy();
    expect(screen.getByRole("option", { name: "GPT-6.1 Sol" })).toBeTruthy();
    fireEvent.click(screen.getByRole("option", { name: model.label }));
    expect(onModelChange).toHaveBeenCalledWith(model.id);
    expect(screen.queryByRole("dialog")).toBeNull();
    rerender(<ProductChat {...props} selectedModelProfile={model.id} selectedReasoningEffort="medium" />);
    expect(screen.getByRole("button", { name: `选择模型和思考程度：${model.label} 中` })).toBeTruthy();
  });

  it("Enter 发送，Shift+Enter 保留换行", () => {
    const send = vi.fn(async () => undefined);
    render(<ProductChat {...productChatProps} message="检查数据" send={send} />);
    const input = screen.getByRole("textbox", { name: "输入消息" });
    fireEvent.keyDown(input, { key: "Enter", shiftKey: true });
    expect(send).not.toHaveBeenCalled();
    fireEvent.keyDown(input, { key: "Enter" });
    expect(send).toHaveBeenCalledOnce();
  });

  it("执行期间可编辑下一条草稿，但 Enter 不会重复发送", () => {
    const send = vi.fn(async () => undefined);
    const setMessage = vi.fn();
    const { rerender } = render(<ProductChat {...productChatProps} message="下一条" busy send={send} setMessage={setMessage} />);
    const input = screen.getByRole("textbox", { name: "输入消息" });
    expect(input).toHaveProperty("disabled", false);
    fireEvent.change(input, { target: { value: "下一条分析" } });
    expect(setMessage).toHaveBeenCalledWith("下一条分析");
    fireEvent.keyDown(input, { key: "Enter" });
    expect(send).not.toHaveBeenCalled();
    expect(screen.queryByRole("button", { name: "发送" })).toBeNull();
    rerender(<ProductChat {...productChatProps} message="下一条分析" send={send} />);
    fireEvent.keyDown(input, { key: "Enter", isComposing: true });
    expect(send).not.toHaveBeenCalled();
    fireEvent.keyDown(input, { key: "Enter" });
    expect(send).toHaveBeenCalledOnce();
  });

  it("用户消息在正文上方显示本轮文件名", () => {
    const dataset = { id: "file-dem", name: "dem", kind: "RASTER", path: "D:\\workspace\\input\\dem.tif", format: "GeoTIFF" };
    const { container } = render(<ProductChat {...productChatProps} datasets={[dataset]} messages={[{ id: "message-file", role: "user", content: "检查这个数据", datasetIds: [dataset.id] }]} />);
    expect(screen.getByText("dem.tif")).toBeTruthy();
    const message = container.querySelector(".chat-message.user")!;
    expect(message.querySelector(".message-resources")?.nextElementSibling?.textContent).toBe("检查这个数据");
  });

  it("新消息和流式增量自动跟随到底部，用户上翻后暂停跟随", () => {
    const height = vi.spyOn(HTMLElement.prototype, "scrollHeight", "get").mockReturnValue(1_000);
    vi.spyOn(HTMLElement.prototype, "clientHeight", "get").mockReturnValue(300);
    const { container, rerender } = render(<ProductChat {...productChatProps} busy streamingReply="第一段" />);
    const history = container.querySelector(".chat-history") as HTMLDivElement;
    expect(history.scrollTop).toBe(1_000);

    history.scrollTop = 100;
    fireEvent.scroll(history);
    rerender(<ProductChat {...productChatProps} busy streamingReply="第一段和第二段" />);
    expect(history.scrollTop).toBe(100);
    expect(screen.getByRole("button", { name: "回到最新消息" })).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "回到最新消息" }));
    expect(history.scrollTop).toBe(1_000);
    expect(screen.queryByRole("button", { name: "回到最新消息" })).toBeNull();

    history.scrollTop = 700;
    fireEvent.scroll(history);
    rerender(<ProductChat {...productChatProps} busy streamingReply="第一段、第二段和第三段" />);
    expect(history.scrollTop).toBe(1_000);
    height.mockReturnValue(1_400);
    notifyResize();
    expect(history.scrollTop).toBe(1_400);
    history.scrollTop = 100;
    fireEvent.scroll(history);
    notifyResize();
    expect(history.scrollTop).toBe(100);
  });

});

describe("ApprovalCard", () => {
  it("只展示安全参数摘要并支持批准/拒绝", () => {
    const onApprove = vi.fn(async () => undefined);
    const onDeny = vi.fn(async () => undefined);
    render(<ApprovalCard approval={approval} busy={false} onApprove={onApprove} onDeny={onDeny} />);
    expect(screen.getByText("该操作将生成新的结果数据。")).toBeTruthy();
    expect(screen.getByText(/<已隐藏>/)).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "批准并继续" }));
    fireEvent.click(screen.getByRole("button", { name: "拒绝" }));
    expect(onApprove).toHaveBeenCalledOnce();
    expect(onDeny).toHaveBeenCalledOnce();
  });

});

describe("MapViewer", () => {
  it("展示矢量预览和数量限制提示", async () => {
    vi.spyOn(api, "datasetPreview").mockResolvedValue({
      dataset_id: "dataset-1", kind: "VECTOR", crs: "EPSG:4326", source_crs: "EPSG:4326", bbox: [0, 0, 1, 1], feature_count: 20, truncated: true,
      geojson: { type: "FeatureCollection", features: [{ type: "Feature", geometry: { type: "Point", coordinates: [0, 0] }, properties: {} }] },
      columns: [], rows: [],
    });
    render(<MapViewer datasetId="dataset-1" title="道路" />);
    expect(await screen.findByRole("img", { name: "道路地图预览" })).toBeTruthy();
    expect(screen.getByText("仅显示前 1 个要素")).toBeTruthy();
  });

});

const runRecord = (status: Run["status"]): Run => ({
  id: `run-${status.toLowerCase()}`, parent_run_id: null, conversation_id: "conversation-1", task_id: "task-1", agent_id: "main", status,
  turn_count: 0, tool_call_count: 0, metadata: { goal: "检查道路" },
});

describe("RunPanel", () => {
  const renderRunPanel = (status: Run["status"], overrides: Partial<ComponentProps<typeof RunPanel>> = {}) => {
    const props = { runs: [runRecord(status)], selectedRunId: null, events: [], onSelect: vi.fn(async () => undefined), onCancel: vi.fn(async () => undefined), onResume: vi.fn(async () => undefined), onRetry: vi.fn(async () => undefined), onDelete: vi.fn(async () => undefined), onDeleteMany: vi.fn(async () => undefined), busy: false, ...overrides };
    render(<RunPanel {...props} />);
    return props;
  };

  it("中断运行显示恢复，失败运行不显示恢复", () => {
    const props = renderRunPanel("INTERRUPTED");
    fireEvent.click(screen.getByRole("button", { name: "从检查点恢复" }));
    expect(props.onResume).toHaveBeenCalledWith("run-interrupted");
    expect(screen.queryByRole("button", { name: "取消" })).toBeNull();
  });

  it("运行详情不展示内部审核事件", () => {
    renderRunPanel("COMPLETED", { events: [{ id: "review-hidden", run_id: "run-completed", event_type: "VerificationFailed",
      message: "completion_review 内部反馈", sequence: 1, timestamp: "2026-01-01T10:00:00Z", payload: { scope: "completion_review" } },
      { id: "protocol-hidden", run_id: "run-completed", event_type: "DecisionMade", message: "model_protocol 内部校验", sequence: 2, timestamp: "2026-01-01T10:00:01Z", payload: { scope: "model_protocol" } },
      { id: "task-hidden", run_id: "run-completed", event_type: "DecisionMade", message: "task_association 内部关联", sequence: 3, timestamp: "2026-01-01T10:00:02Z", payload: { scope: "task_association" } }] });
    expect(screen.queryByText(/completion_review/)).toBeNull();
    expect(screen.queryByText(/model_protocol/)).toBeNull();
    expect(screen.queryByText(/task_association/)).toBeNull();
    expect(screen.getByText("执行记录 · 0 个事件").closest("details")?.open).toBe(false);
  });

  it("结果正文和警告优先展示，技术证据与事件默认折叠", () => {
    renderRunPanel("COMPLETED", { result: { agent_id: "main", status: "PARTIAL", summary: "## 分析结果\n\n已生成 **区域统计**。", findings: [], datasets: [], artifacts: [], evidence: [{ call_id: "call-internal" }], warnings: ["部分区域缺少有效像元"], trace_id: "trace-internal" } });
    expect(screen.getByRole("heading", { name: "运行结果" })).toBeTruthy();
    expect(screen.getByText("区域统计").tagName).toBe("STRONG");
    expect(screen.getByText("部分区域缺少有效像元").closest("details")).toBeNull();
    const details = screen.getByText("技术信息与证据").closest("details")!;
    expect(details.open).toBe(false);
    fireEvent.click(screen.getByText("技术信息与证据"));
    expect(details.open).toBe(true);
    expect(screen.getByText("trace-internal")).toBeTruthy();
  });

  it("失败主运行经确认才能重试原请求，不混用检查点恢复", () => {
    const props = renderRunPanel("FAILED");
    expect(screen.queryByRole("button", { name: "从检查点恢复" })).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "重试原请求" }));
    expect(props.onRetry).not.toHaveBeenCalled();
    expect(screen.getByText(/可能再次执行已完成的操作/)).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "确认重试" }));
    expect(props.onRetry).toHaveBeenCalledWith("run-failed");
    expect(props.onResume).not.toHaveBeenCalled();
  });

  it("运行详情可以切换所有支持预览的关联数据，不把第一份标作最终结果", async () => {
    vi.spyOn(api, "datasetPreview").mockImplementation(async (id) => ({ dataset_id: id, kind: "TABLE", truncated: false, columns: ["value"], rows: [{ value: id }] }));
    vi.spyOn(api, "datasetLineage").mockResolvedValue([]);
    const datasets = ["first", "second"].map((id) => ({ id, name: id, path: `${id}.csv`, kind: "TABLE", format: "csv" }));
    renderRunPanel("COMPLETED", { datasets, result: { agent_id: "main", status: "SUCCESS", summary: "完成", datasets: ["first", "second"], artifacts: [], findings: [], warnings: [], evidence: [], trace_id: "trace-2" } });
    expect(await screen.findByRole("cell", { name: "first" })).toBeTruthy();
    fireEvent.change(screen.getByRole("combobox", { name: "选择预览数据" }), { target: { value: "second" } });
    expect(await screen.findByRole("cell", { name: "second" })).toBeTruthy();
    expect(screen.queryByRole("cell", { name: "first" })).toBeNull();
  });

  it("副作用未确认的运行不提供重试按钮", () => {
    renderRunPanel("FAILED", { runs: [{ ...runRecord("FAILED"), error: "SIDE_EFFECT_UNCERTAIN" }] });
    expect(screen.queryByRole("button", { name: "重试原请求" })).toBeNull();
  });

});

describe("流式回答", () => {
  it("通用进度不泄露工具名，落库答复以最终结果为准，不拼接内部草稿", async () => {
    const user = { id: "user-stream", username: "streamer", display_name: "测试", is_active: true, created_at: "2026-01-01T00:00:00Z", updated_at: "2026-01-01T00:00:00Z" };
    const conversation = { id: "conversation-stream", title: "流式测试", created_at: "2026-01-01T00:00:00Z", updated_at: "2026-01-01T00:00:00Z" };
    vi.spyOn(api, "me").mockResolvedValue(user);
    vi.spyOn(api, "profile").mockResolvedValue({ user_id: user.id, language: "zh-CN", response_style: "balanced", measurement_system: "metric", updated_at: user.updated_at });
    vi.spyOn(api, "datasets").mockResolvedValue([]);
    vi.spyOn(api, "runs").mockResolvedValue([]);
    vi.spyOn(api, "approvals").mockResolvedValue([]);
    vi.spyOn(api, "conversations").mockResolvedValue([conversation]);
    vi.spyOn(api, "messages").mockResolvedValue([]);
    vi.spyOn(api, "modelStatus").mockResolvedValue({ configured: true, source: "test", profiles: [] });

    let callbacks!: Parameters<typeof api.streamMessage>;
    let finish!: (response: MessageResponse) => void;
    const pending = Object.assign(new Promise<MessageResponse>((resolve) => { finish = resolve; }), { cancel: vi.fn() });
    vi.spyOn(api, "streamMessage").mockImplementation((...args) => { callbacks = args; return pending; });
    const { container, unmount } = render(<App />);
    await screen.findByRole("button", { name: "删除对话 流式测试" });
    expect(api.conversations).toHaveBeenCalledOnce();
    const input = screen.getByRole("textbox", { name: "输入消息" });
    fireEvent.change(input, { target: { value: "查看数据" } });
    await waitFor(() => expect((screen.getByRole("button", { name: "发送" }) as HTMLButtonElement).disabled).toBe(false));
    fireEvent.click(screen.getByRole("button", { name: "发送" }));
    expect(readConversationDrafts(user.id)[conversation.id]).toBeUndefined();
    fireEvent.change(input, { target: { value: "任务完成后再做统计" } });
    fireEvent.keyDown(input, { key: "Enter" });
    const run = { ...runRecord("RUNNING"), conversation_id: conversation.id };
    const started: Event = { id: "start-1", run_id: run.id, event_type: "ModelResponseStarted", message: "正在思考", sequence: 1, timestamp: user.created_at, payload: { turn: 1 } };
    act(() => { callbacks[3](run); callbacks[4](started); });
    expect(screen.getByText("正在思考")).toBeTruthy();
    expect(container.querySelector(".streaming-message")).toBeNull();
    act(() => callbacks[5]("我先查看数据。"));
    expect(container.querySelector(".streaming-message")?.textContent).toBe("我先查看数据。");
    act(() => callbacks[4]({ id: "prepare", run_id: run.id, event_type: "ToolPreparing", message: "正在准备 1 个工具调用", sequence: 2, timestamp: user.created_at, payload: { tools: ["dataset.inspect"], tool_count: 1 } }));
    expect(screen.getByText("正在准备")).toBeTruthy();
    expect(screen.queryByText(/检查数据集/)).toBeNull();
    expect(container.querySelector(".streaming-message")?.textContent).toBe("我先查看数据。");
    act(() => callbacks[4]({ ...started, id: "start-2", sequence: 3, payload: { turn: 2 } }));
    act(() => { callbacks[5]("最终"); callbacks[5]("答案。"); });
    expect(container.querySelector(".streaming-message")?.textContent).toBe("我先查看数据。最终答案。");
    await act(async () => finish({ request_id: "request-stream", route: "execution", message: "最终答案。", run: { ...run, status: "COMPLETED" },
      result: { agent_id: "main", status: "SUCCESS", summary: "最终答案。", findings: [], datasets: [], artifacts: [], evidence: [], warnings: [], trace_id: run.id } }));
    expect(container.querySelector(".streaming-message")).toBeNull();
    expect(container.querySelector(".execution-answer")?.textContent).toBe("最终答案。");
    expect(api.streamMessage).toHaveBeenCalledOnce();
    expect(input).toHaveProperty("value", "任务完成后再做统计");
    expect(readConversationDrafts(user.id)[conversation.id].message).toBe("任务完成后再做统计");
    unmount();
    render(<App />);
    await screen.findByRole("button", { name: "删除对话 流式测试" });
    expect(screen.getByRole("textbox", { name: "输入消息" })).toHaveProperty("value", "任务完成后再做统计");
    expect(api.streamMessage).toHaveBeenCalledOnce();
  });
});

describe("会话草稿存储", () => {
  it("按账号和会话隔离，仅保留未发送的文字和资源引用", () => {
    const first = { ...emptyDraft(), message: "分析甲", selectedDatasetIds: ["dataset-a"], uploadedFiles: [{ id: "upload-a", name: "边界.shp" }] };
    const second = { ...emptyDraft(), message: "分析乙" };
    saveConversationDrafts("user-a", { "conv-a": first, "conv-b": second });
    saveConversationDrafts("user-b", { "conv-a": second });
    expect(readConversationDrafts("user-a")).toEqual({ "conv-a": first, "conv-b": second });
    expect(readConversationDrafts("user-b")).toEqual({ "conv-a": second });
    saveConversationDrafts("user-a", { "conv-a": emptyDraft(), "conv-b": second });
    expect(readConversationDrafts("user-a")["conv-a"]).toBeUndefined();
    saveConversationDrafts("user-a", {});
    expect(readConversationDrafts("user-a")).toEqual({});
    expect(readConversationDrafts("user-b")["conv-a"]).toEqual(second);
  });
});
