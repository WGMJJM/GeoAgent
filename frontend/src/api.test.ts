import { afterEach, describe, expect, it, vi } from "vitest";
import { api, MessageResponse } from "./api";

function messageResponse(requestId: string, summary: string): MessageResponse {
  const runId = `run-${requestId}`;
  return { request_id: requestId, route: "execution", message: summary,
    run: { id: runId, agent_id: "main", status: "COMPLETED", turn_count: 1, tool_call_count: 0, metadata: {} },
    result: { agent_id: "main", status: "SUCCESS", summary, findings: [], datasets: [], artifacts: [], evidence: [], warnings: [], trace_id: runId } };
}

afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
});

describe("前端 API 契约", () => {
  it("重试使用独立入口，等待完整运行不被普通查询短超时中断", async () => {
    vi.useFakeTimers();
    let resolve!: (response: Response) => void;
    const fetchMock = vi.spyOn(globalThis, "fetch").mockImplementation(() => new Promise((finish) => { resolve = finish; }));
    const pending = api.retryRun("run-failed");
    await vi.advanceTimersByTimeAsync(20_000);
    expect(fetchMock.mock.calls[0][0]).toBe("/api/v1/runs/run-failed/retry");
    expect((fetchMock.mock.calls[0][1]?.signal as AbortSignal).aborted).toBe(false);
    resolve(new Response(JSON.stringify({ retry_of: "run-failed", run_id: "new-run" }), { status: 200 }));
    await expect(pending).resolves.toMatchObject({ retry_of: "run-failed", run_id: "new-run" });
  });

  it("Shapefile 文件组通过一次请求上传", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(new Response(JSON.stringify({ dataset: { id: "ds-shp", name: "roads", kind: "VECTOR", path: "roads.shp", format: "shp" } }), { status: 200 }));
    const files = [
      new File(["shp"], "roads.shp"),
      new File(["shx"], "roads.shx"),
      new File(["dbf"], "roads.dbf"),
    ];

    await expect(api.uploadShapefile(files)).resolves.toMatchObject({ id: "ds-shp", format: "shp" });
    expect(fetchMock.mock.calls[0][0]).toBe("/api/v1/attachments/shapefile");
    const body = fetchMock.mock.calls[0][1]?.body as FormData;
    expect(body.getAll("files")).toHaveLength(3);
    expect(fetchMock.mock.calls[0][1]?.headers).toBeUndefined();
  });

  it("普通附件保留单文件表单与上传超时", async () => {
    vi.useFakeTimers();
    let finish!: (response: Response) => void;
    const fetchMock = vi.spyOn(globalThis, "fetch").mockImplementation(() => new Promise((resolve) => { finish = resolve; }));
    const file = new File(["text"], "example.txt");
    const pending = api.uploadAttachment(file);
    await vi.advanceTimersByTimeAsync(20_000);
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/v1/attachments");
    expect((init?.body as FormData).get("file")).toBe(file);
    expect(init?.signal?.aborted).toBe(false);
    expect(init?.headers).toBeUndefined();
    finish(new Response(JSON.stringify({ dataset: { id: "ds-text" } }), { status: 200 }));
    await expect(pending).resolves.toMatchObject({ id: "ds-text" });
    expect(vi.getTimerCount()).toBe(0);
  });

  it.each([
    ['{"detail":"无权上传"}', "无权上传"],
    ["服务不可用", "服务不可用"],
    ["", "文件上传失败（403）"],
  ])("上传失败保留错误信息：%s", async (body, message) => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(new Response(body, { status: 403 }));
    await expect(api.uploadAttachment(new File(["text"], "example.txt"))).rejects.toMatchObject({ status: 403, message });
  });


  it("POST SSE 提交完整请求，并复用登录 Cookie", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockImplementation(async (_url, init) => {
      const pipe = ssePipe(init?.signal);
      pipe.send("response", messageResponse("request-1", "已处理"));
      pipe.close();
      return pipe.response;
    });
    await api.streamMessage("规划道路缓冲区", ["dataset-1"], ["dataset-2"], vi.fn(), vi.fn(), vi.fn(), "conversation-1", "qwen", undefined, "run-waiting", "xhigh");
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/v1/messages/stream");
    expect(init).toMatchObject({ method: "POST", credentials: "include", headers: { Accept: "text/event-stream" } });
    expect(JSON.parse(init?.body as string)).toMatchObject({ message: "规划道路缓冲区", conversation_id: "conversation-1", dataset_ids: ["dataset-1"], attachment_ids: ["dataset-2"], model_profile: "qwen", reasoning_effort: "xhigh", reply_to_run_id: "run-waiting" });
    expect(JSON.parse(init?.body as string)).not.toHaveProperty("execution_mode");
    expect(JSON.parse(init?.body as string)).not.toHaveProperty("planning_session_id");
  });

  it("按 SSE 事件边界解码中文、CRLF 和多行 data，最终结果前已收到正文", async () => {
    const pipe = ssePipe();
    vi.spyOn(globalThis, "fetch").mockResolvedValue(pipe.response);
    const onDelta = vi.fn();
    const onRun = vi.fn();
    const onEvent = vi.fn();
    const pending = api.streamMessage("你好", [], [], onRun, onEvent, onDelta);
    let completed = false;
    void pending.then(() => { completed = true; });
    const text = ': keepalive\r\nevent: delta\r\ndata: {"content":\r\ndata: "第一段🌏"}\r\n\r\n';
    // 每个 UTF-8 字节单独到达，同时切开中文、emoji 和 CRLF。
    for (const byte of new TextEncoder().encode(text)) pipe.write(new Uint8Array([byte]));
    await vi.waitFor(() => expect(onDelta).toHaveBeenCalledWith("第一段🌏", undefined));
    expect(completed).toBe(false);
    const result = messageResponse("utf8", "第一段🌏第二段");
    const event = { id: "event-1", run_id: result.run.id, event_type: "RunCompleted" };
    const usage = { local_input_tokens: 100, local_output_tokens: 5 };
    // 多条事件合并在一次网络读取中。
    pipe.write(new TextEncoder().encode(
      packet("run", result.run) + packet("event", event) + packet("usage", { token_usage: usage }) +
      packet("delta", { content: "第二段" }) + packet("response", result),
    ));
    await expect(pending).resolves.toEqual(result);
    expect(onRun).toHaveBeenCalledWith(result.run);
    expect(onEvent).toHaveBeenCalledWith(event);
    expect(onDelta.mock.calls).toEqual([["第一段🌏", undefined], ["", usage], ["第二段", undefined]]);
    expect(pipe.cancel).toHaveBeenCalledOnce();
  });

  it("不同请求使用独立 SSE 响应，回调不会串线", async () => {
    const pipes: ReturnType<typeof ssePipe>[] = [];
    vi.spyOn(globalThis, "fetch").mockImplementation(async (_url, init) => {
      const pipe = ssePipe(init?.signal);
      pipes.push(pipe);
      return pipe.response;
    });
    const first = vi.fn();
    const second = vi.fn();
    const requestA = api.streamMessage("任务 A", [], [], vi.fn(), vi.fn(), first, "conversation-a");
    const requestB = api.streamMessage("任务 B", [], [], vi.fn(), vi.fn(), second, "conversation-b");
    pipes[0].send("delta", { content: "AAA" });
    pipes[1].send("delta", { content: "BBB" });
    pipes[1].send("response", messageResponse("b", "完成 B"));
    pipes[0].send("response", messageResponse("a", "完成 A"));
    await expect(requestA).resolves.toMatchObject({ request_id: "a" });
    await expect(requestB).resolves.toMatchObject({ request_id: "b" });
    expect(first.mock.calls).toEqual([["AAA", undefined]]);
    expect(second.mock.calls).toEqual([["BBB", undefined]]);
  });

  it.each([
    [packet("delta", { content: "半截回答" }), "未收到最终结果"],
    ['event: response\ndata: ' + JSON.stringify(messageResponse("cut", "未完整发送")), "未收到最终结果"],
    ['event: delta\ndata: broken-json\n\n', "无效的实时消息"],
    [packet("error", { message: "当前用户无权访问指定数据集" }), "无权访问"],
  ])("流中断或报错时拒绝完成，不自动重放请求：%s", async (body, error) => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(new Response(body, { headers: { "Content-Type": "text/event-stream" } }));
    await expect(api.streamMessage("测试", [], [], vi.fn(), vi.fn(), vi.fn())).rejects.toThrow(error);
    expect(fetchMock).toHaveBeenCalledOnce();
  });

  it("HTTP 登录错误和非 SSE 响应被明确识别", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(new Response('{"detail":"请先登录"}', { status: 401 }))
      .mockResolvedValueOnce(new Response("<html>代理错误</html>", { headers: { "Content-Type": "text/html" } }));
    await expect(api.streamMessage("测试", [], [], vi.fn(), vi.fn(), vi.fn())).rejects.toMatchObject({ status: 401, message: "请先登录" });
    await expect(api.streamMessage("测试", [], [], vi.fn(), vi.fn(), vi.fn())).rejects.toThrow("未返回有效的 SSE 响应");
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });

  it("SSE heartbeat 刷新连接超时，但不算执行进展；取消会中止 HTTP 流", async () => {
    vi.useFakeTimers();
    let pipe!: ReturnType<typeof ssePipe>;
    let signal!: AbortSignal;
    vi.spyOn(globalThis, "fetch").mockImplementation(async (_url, init) => {
      signal = init!.signal!;
      pipe = ssePipe(signal);
      return pipe.response;
    });
    const onProgress = vi.fn();
    const pending = api.streamMessage("心跳任务", [], [], vi.fn(), vi.fn(), vi.fn(), undefined, undefined, onProgress);
    const rejection = expect(pending).rejects.toThrow("请求已取消");
    await vi.advanceTimersByTimeAsync(50_000);
    pipe.send("heartbeat", {});
    await vi.advanceTimersByTimeAsync(50_000);
    expect(signal.aborted).toBe(false);
    expect(onProgress).not.toHaveBeenCalled();
    pending.cancel();
    await rejection;
    expect(signal.aborted).toBe(true);
    expect(vi.getTimerCount()).toBe(0);
  });

  it("SSE 长时间无字节返回时超时并释放请求", async () => {
    vi.useFakeTimers();
    let signal!: AbortSignal;
    vi.spyOn(globalThis, "fetch").mockImplementation(async (_url, init) => {
      signal = init!.signal!;
      return ssePipe(signal).response;
    });
    const pending = api.streamMessage("超时任务", [], [], vi.fn(), vi.fn(), vi.fn());
    const rejection = expect(pending).rejects.toThrow("长时间无响应");
    await vi.advanceTimersByTimeAsync(60_001);
    await rejection;
    expect(signal.aborted).toBe(true);
    expect(vi.getTimerCount()).toBe(0);
  });

  it("收到响应头之前也可以取消 SSE 请求", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation((_url, init) => new Promise((_resolve, reject) => {
      init?.signal?.addEventListener("abort", () => reject(new DOMException("aborted", "AbortError")));
    }));
    const pending = api.streamMessage("取消任务", [], [], vi.fn(), vi.fn(), vi.fn());
    const rejection = expect(pending).rejects.toThrow("请求已取消");
    pending.cancel();
    await rejection;
  });

  it("普通 HTTP 请求在超时后终止", async () => {
    vi.useFakeTimers();
    vi.spyOn(globalThis, "fetch").mockImplementation((_input, init) => new Promise((_resolve, reject) => {
      init?.signal?.addEventListener("abort", () => reject(new DOMException("请求超时", "AbortError")));
    }));
    const pending = api.run("run-timeout");
    const rejection = expect(pending).rejects.toMatchObject({ name: "AbortError" });
    await vi.advanceTimersByTimeAsync(15_001);
    await rejection;
  });
});

function packet(event: string, data: unknown): string {
  return `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`;
}

function ssePipe(signal?: AbortSignal | null) {
  let controller!: ReadableStreamDefaultController<Uint8Array>;
  const cancel = vi.fn();
  const body = new ReadableStream<Uint8Array>({ start(value) { controller = value; }, cancel });
  signal?.addEventListener("abort", () => controller.error(new DOMException("aborted", "AbortError")), { once: true });
  return {
    response: new Response(body, { headers: { "Content-Type": "text/event-stream; charset=utf-8" } }),
    write: (value: Uint8Array) => controller.enqueue(value),
    send: (event: string, data: unknown) => controller.enqueue(new TextEncoder().encode(packet(event, data))),
    close: () => controller.close(),
    cancel,
  };
}
