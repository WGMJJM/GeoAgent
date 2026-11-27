import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { api, DatasetPreview, Run } from "./api";
import { ChatBubble } from "./App";
import { DatasetPreviewButton, MapViewer } from "./components/MapViewer";
import { DatasetPanel } from "./components/DatasetPanel";
import { DatasetActions } from "./components/DatasetActions";
import { MarkdownContent } from "./components/MarkdownContent";

let reveal: () => void;
const dataset = { id: "area", name: "区域边界", kind: "VECTOR", path: "input/area.shp", format: "Shapefile" };

it("复制完整回复保留 Markdown，复制失败不影响回答", async () => {
  const writeText = vi.fn().mockResolvedValueOnce(undefined).mockRejectedValueOnce(new Error("denied"));
  vi.stubGlobal("navigator", { clipboard: { writeText } });
  const props = { onShowRun: vi.fn(), onReplyToRun: vi.fn() };
  const { rerender } = render(<ChatBubble {...props} item={{ id: "a", role: "assistant", content: "**分析完成**" }} />);
  fireEvent.click(screen.getByRole("button", { name: "复制回复" }));
  await screen.findByRole("button", { name: "已复制回复" });
  expect(writeText).toHaveBeenCalledWith("**分析完成**");
  rerender(<ChatBubble {...props} item={{ id: "b", role: "assistant", content: "下一次结果" }} />);
  fireEvent.click(screen.getByRole("button", { name: "复制回复" }));
  expect(await screen.findByText("复制失败，请手动选择回复文字。")).toBeTruthy();
  expect(screen.getByText("下一次结果")).toBeTruthy();
});

it("Markdown 流式增量保留节点并渲染表格、代码复制，不执行 HTML 或自动加载远程图片", async () => {
  const writeText = vi.fn().mockResolvedValue(undefined);
  vi.stubGlobal("navigator", { clipboard: { writeText } });
  const content = "## 结果\n\n**已完成**\n\n| 名称 | 数量 |\n|---|---|\n| 区域 | 3 |\n\n```python\nprint(3)\n```\n\n";
  const { container, rerender } = render(<MarkdownContent content={content} />);
  const heading = screen.getByRole("heading", { name: "结果" });
  expect(screen.getByRole("cell", { name: "区域" })).toBeTruthy();
  expect(screen.getByText("已完成").tagName).toBe("STRONG");
  fireEvent.click(screen.getByRole("button", { name: "复制代码" }));
  await screen.findByRole("button", { name: "已复制" });
  expect(writeText).toHaveBeenCalledWith("print(3)\n");
  rerender(<MarkdownContent content={content + '<script>alert(1)</script>\n\n[危险](javascript:alert%281%29)\n\n![图片](https://example.com/a.png)\n\n继续内容'} />);
  expect(screen.getByRole("heading", { name: "结果" })).toBe(heading);
  expect(container.querySelector("script,iframe,img")).toBeNull();
  expect(screen.queryByRole("link", { name: "危险" })).toBeNull();
  expect(screen.getByRole("link", { name: "图片" }).getAttribute("rel")).toContain("noreferrer");
});

it("数据列表组合筛选使用真实会话引用，不将同名文件误纳入会话", () => {
  const onUse = vi.fn();
  render(<DatasetPanel datasets={[dataset, { ...dataset, id: "other" }, { ...dataset, id: "dem", name: "DEM 结果", kind: "RASTER", format: "GeoTIFF", created_by_run_id: "run-1" }]} conversationDatasetIds={new Set(["area", "dem"])} selectedDatasetIds={[]} onUse={onUse} onRemove={vi.fn()} onRegister={vi.fn()} busy={false} />);
  expect(screen.getAllByRole("button", { name: "查看 区域边界" })).toHaveLength(2);
  fireEvent.click(screen.getByRole("button", { name: "当前会话 · 2" }));
  expect(screen.getAllByRole("button", { name: "查看 区域边界" })).toHaveLength(1);
  fireEvent.change(screen.getByRole("searchbox"), { target: { value: "dem" } });
  expect(screen.getByText("生成数据")).toBeTruthy();
  fireEvent.click(screen.getByRole("button", { name: "用于下一条消息" }));
  expect(onUse).toHaveBeenCalledWith("dem");
  fireEvent.change(screen.getByRole("combobox"), { target: { value: "VECTOR" } });
  expect(screen.getByText("没有符合当前筛选条件的数据集。")).toBeTruthy();
  fireEvent.change(screen.getByRole("searchbox"), { target: { value: "" } });
  expect(screen.getByRole("button", { name: "查看 区域边界" })).toBeTruthy();
});

it("卡片可选择、下载和查看同一份属性，已选择时不重复添加", async () => {
  vi.spyOn(api, "datasetPreview").mockResolvedValue(vector);
  vi.spyOn(api, "datasetLineage").mockResolvedValue([]);
  const onUse = vi.fn();
  const { rerender } = render(<DatasetActions dataset={dataset} onUse={onUse} />);
  expect(screen.getByRole("link", { name: "下载" }).getAttribute("href")).toBe(api.datasetUrl("area"));
  expect(screen.getByRole("link", { name: "下载" }).getAttribute("title")).toContain("ZIP");
  fireEvent.click(screen.getByRole("button", { name: "用于下一条消息" }));
  expect(onUse).toHaveBeenCalledExactlyOnceWith("area");
  rerender(<DatasetActions dataset={dataset} onUse={onUse} selected />);
  expect(screen.getByRole("button", { name: "已加入下一条" })).toHaveProperty("disabled", true);
  fireEvent.click(screen.getByRole("button", { name: "属性" }));
  const dialog = screen.getByRole("dialog", { name: "数据集属性" });
  expect(within(dialog).getByText("input/area.shp")).toBeTruthy();
  await within(dialog).findByRole("img", { name: "区域边界地图预览" });
  fireEvent.click(within(dialog).getByRole("button", { name: "关闭属性" }));
  expect(screen.queryByRole("dialog")).toBeNull();
});
beforeEach(() => {
  vi.stubGlobal("IntersectionObserver", class {
    constructor(callback: IntersectionObserverCallback) { reveal = () => callback([{ isIntersecting: true }] as IntersectionObserverEntry[], this as unknown as IntersectionObserver); }
    observe() {} disconnect() {}
  });
  // jsdom 不实现原生 dialog；仅补开关，真实焦点、滚轮和拖动另做浏览器检查。
  Object.defineProperty(HTMLDialogElement.prototype, "showModal", { configurable: true, value: function (this: HTMLDialogElement) { this.setAttribute("open", ""); } });
  Object.defineProperty(HTMLDialogElement.prototype, "close", { configurable: true, value: function (this: HTMLDialogElement) { this.removeAttribute("open"); } });
});
afterEach(() => { cleanup(); vi.restoreAllMocks(); vi.unstubAllGlobals(); Reflect.deleteProperty(HTMLDialogElement.prototype, "showModal"); Reflect.deleteProperty(HTMLDialogElement.prototype, "close"); });

const vector: DatasetPreview = { dataset_id: "area", kind: "VECTOR", columns: ["name"], rows: [], truncated: false, feature_count: 2, geojson: { type: "FeatureCollection", features: [
  { geometry: { type: "Polygon", coordinates: [[[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]], [[2, 2], [4, 2], [4, 4], [2, 4], [2, 2]]] }, properties: { name: "研究区" } },
  { geometry: { type: "MultiPoint", coordinates: [[2, 3], [7, 8]] }, properties: { name: "采样点" } },
] } };

it("缩略卡片可见后才读取，放大复用结果并支持缩放、属性和关闭", async () => {
  const request = vi.spyOn(api, "datasetPreview").mockResolvedValue(vector);
  const { container } = render(<MapViewer datasetId="area" title="研究区" compact />);
  expect(request).not.toHaveBeenCalled();
  act(() => reveal());
  await screen.findByRole("img", { name: "研究区地图预览" });
  expect(container.querySelector('path[fill-rule="evenodd"]')).toBeTruthy();
  expect(container.querySelectorAll("circle")).toHaveLength(2);
  fireEvent.click(screen.getByRole("button", { name: "放大查看 研究区" }));
  const dialog = screen.getByRole("dialog", { name: "研究区预览" });
  fireEvent.click(within(dialog).getByRole("button", { name: "放大" }));
  expect(within(dialog).getByText("125%")).toBeTruthy();
  fireEvent.click(within(dialog).getByRole("button", { name: "要素 1" }));
  expect(within(dialog).getByRole("cell", { name: "研究区" })).toBeTruthy();
  fireEvent.keyDown(within(dialog).getByRole("button", { name: "要素 2" }), { key: "Enter" });
  expect(within(dialog).getByRole("cell", { name: "采样点" })).toBeTruthy();
  fireEvent.keyDown(within(dialog).getByRole("button", { name: "要素 1" }), { key: " " });
  expect(within(dialog).getByRole("cell", { name: "研究区" })).toBeTruthy();
  fireEvent.click(within(dialog).getByRole("button", { name: "复位" }));
  expect(within(dialog).getByText("100%")).toBeTruthy();
  expect(request).toHaveBeenCalledTimes(1);
  fireEvent.click(within(dialog).getByRole("button", { name: "关闭预览" }));
  expect(screen.queryByRole("dialog")).toBeNull();
});

it("附件按需打开图像，支持取消关闭", async () => {
  const request = vi.spyOn(api, "datasetPreview").mockResolvedValue({ ...vector, kind: "RASTER", geojson: null, image_data_url: "data:image/png;base64,fixture", render_note: "第 1 波段 · 灰度拉伸" });
  render(<DatasetPreviewButton datasetId="dem" title="高程" />);
  expect(request).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole("button", { name: "查看 高程" }));
  const image = await screen.findByRole("img", { name: "高程地图预览" });
  expect(image.querySelector("image")?.getAttribute("href")).toBe("data:image/png;base64,fixture");
  expect(screen.getByText("第 1 波段 · 灰度拉伸")).toBeTruthy();
  fireEvent(screen.getByRole("dialog"), new Event("cancel", { bubbles: false, cancelable: true }));
  expect(screen.queryByRole("dialog")).toBeNull();
});

it("要素属性逐行展示、搜索原字段和值，保留零值精度并按需展开长内容", async () => {
  const properties = { name: "贵州省", pm2_5_2020: 7.246826, zero: 0, missing: null, blank: "", enabled: false, description: "完整的属性内容。".repeat(20) };
  const data = { ...vector, columns: Object.keys(properties), geojson: { ...vector.geojson!, features: [{ geometry: { type: "Point", coordinates: [0, 0] }, properties }, { geometry: { type: "Point", coordinates: [1, 1] }, properties: { ...properties, name: "四川省" } }] } };
  vi.spyOn(api, "datasetPreview").mockResolvedValue(data);
  render(<DatasetPreviewButton datasetId="area" title="区域" />);
  fireEvent.click(screen.getByRole("button", { name: "查看 区域" }));
  await screen.findByText("尚未选择");
  fireEvent.click(screen.getByRole("button", { name: "要素 1" }));
  const panel = screen.getByRole("region", { name: "要素属性" });
  expect(within(panel).getByRole("rowheader", { name: "pm2_5_2020" })).toBeTruthy();
  expect(within(panel).getByRole("cell", { name: "7.246826" })).toBeTruthy();
  expect(within(panel).getByRole("cell", { name: "0" })).toBeTruthy();
  expect(within(panel).getByRole("cell", { name: "false" })).toBeTruthy();
  expect(within(panel).getByRole("cell", { name: "空文本" })).toBeTruthy();
  expect(within(panel).getByRole("cell", { name: "—" })).toBeTruthy();
  const longText = within(panel).getByText(properties.description);
  expect(longText.closest("details")?.open).toBe(false);
  fireEvent.click(within(panel).getByText(/展开预览内容/));
  expect(longText.closest("details")?.open).toBe(true);
  fireEvent.change(within(panel).getByRole("searchbox"), { target: { value: "PM2" } });
  expect(within(panel).queryByRole("cell", { name: "贵州省" })).toBeNull();
  expect(within(panel).getByRole("cell", { name: "7.246826" })).toBeTruthy();
  fireEvent.change(within(panel).getByRole("searchbox"), { target: { value: "不存在" } });
  expect(within(panel).getByText("没有匹配的字段或值")).toBeTruthy();
  fireEvent.click(within(panel).getByRole("button", { name: "清除字段搜索" }));
  fireEvent.change(within(panel).getByRole("searchbox"), { target: { value: "贵州" } });
  expect(within(panel).getByRole("cell", { name: "贵州省" })).toBeTruthy();
  fireEvent.click(screen.getByRole("button", { name: "要素 2" }));
  const nextPanel = screen.getByRole("region", { name: "要素属性" });
  expect(within(nextPanel).getByRole("cell", { name: "四川省" })).toBeTruthy();
  expect(within(nextPanel).getByRole("searchbox")).toHaveProperty("value", "");
});

it("预览编码切换只重新读取当前数据，失败保留切换入口且忽略过期响应", async () => {
  const data = { ...vector, supports_encoding: true };
  let resolveUtf8!: (value: DatasetPreview) => void;
  const request = vi.spyOn(api, "datasetPreview").mockResolvedValueOnce(data)
    .mockImplementationOnce(() => new Promise((resolve) => { resolveUtf8 = resolve; }))
    .mockResolvedValueOnce({ ...data, render_note: "GB18030 读取结果" })
    .mockRejectedValueOnce(new Error("编码无法读取"))
    .mockResolvedValueOnce(data);
  render(<DatasetPreviewButton datasetId="area" title="区域" />);
  fireEvent.click(screen.getByRole("button", { name: "查看 区域" }));
  const encoding = await screen.findByRole("combobox", { name: "文字编码" });
  fireEvent.change(encoding, { target: { value: "utf-8" } });
  expect(screen.getByRole("status").textContent).toContain("正在加载预览");
  fireEvent.change(encoding, { target: { value: "gb18030" } });
  await screen.findByText("GB18030 读取结果");
  await act(async () => resolveUtf8({ ...data, render_note: "过期 UTF8 结果" }));
  expect(screen.queryByText("过期 UTF8 结果")).toBeNull();
  expect(request).toHaveBeenNthCalledWith(2, "area", "utf-8");
  expect(request).toHaveBeenNthCalledWith(3, "area", "gb18030");
  fireEvent.change(encoding, { target: { value: "utf-8" } });
  expect((await screen.findByRole("alert")).textContent).toContain("请切换文字编码重试");
  expect(screen.queryByText("GB18030 读取结果")).toBeNull();
  fireEvent.change(encoding, { target: { value: "" } });
  await screen.findByRole("img", { name: "区域地图预览" });
  expect(request).toHaveBeenLastCalledWith("area", undefined);
});

it("非 Shapefile 不显示编码选择，数据表保留横向滚动与完整列名", async () => {
  vi.spyOn(api, "datasetPreview").mockResolvedValue({ ...vector, kind: "TABLE", geojson: null, columns: ["pm2_5_2020"], rows: [{ pm2_5_2020: 7.246826 }] });
  render(<DatasetPreviewButton datasetId="table" title="数值表" />);
  fireEvent.click(screen.getByRole("button", { name: "查看 数值表" }));
  const table = await screen.findByRole("region", { name: "数据表，可横向滚动" });
  expect(within(table).getByRole("columnheader", { name: "pm2_5_2020" })).toBeTruthy();
  expect(within(table).getByRole("cell", { name: "7.246826" })).toBeTruthy();
  expect(screen.queryByRole("combobox", { name: "文字编码" })).toBeNull();
});

it("预览读取失败不影响回答，并显示局部错误", async () => {
  vi.spyOn(api, "datasetPreview").mockRejectedValue(new Error("文件不可读取"));
  render(<><p>分析完成</p><MapViewer datasetId="missing" /></>);
  expect(await screen.findByText("预览失败：文件不可读取")).toBeTruthy();
  expect(screen.getByText("分析完成")).toBeTruthy();
});

it("结果卡片只使用该条消息的真实资源引用，恢复运行不会污染旧回复", async () => {
  vi.spyOn(api, "datasetPreview").mockResolvedValue(vector);
  const datasets = [{ id: "area", name: "区域结果", kind: "VECTOR", path: "output/area.shp", format: "Shapefile", created_by_run_id: "run-1" }];
  const run: Run = { id: "run-1", agent_id: "main", status: "COMPLETED", tool_call_count: 1, turn_count: 2, metadata: { result: { agent_id: "main", status: "SUCCESS", summary: "完成", datasets: ["area"], artifacts: [], findings: [], evidence: [], warnings: [], trace_id: "run-1" } } };
  const props = { runs: [run], datasets, onShowRun: vi.fn(), onReplyToRun: vi.fn() };
  const { rerender } = render(<ChatBubble {...props} item={{ id: "old", role: "assistant", content: "请确认范围 area.shp", kind: "execution", runId: run.id, datasetIds: [] }} />);
  expect(screen.queryByRole("button", { name: /放大查看/ })).toBeNull();
  rerender(<ChatBubble {...props} item={{ id: "new", role: "assistant", content: "完成", kind: "execution", runId: run.id, datasetIds: ["area", "area", "unverified"] }} />);
  expect(screen.getAllByRole("button", { name: /放大查看/ })).toHaveLength(1);
  expect(screen.getByText("本次生成")).toBeTruthy();
  rerender(<ChatBubble {...props} item={{ id: "user", role: "user", content: "查看", datasetIds: ["area"] }} />);
  expect(screen.getByRole("button", { name: "查看 区域结果" })).toBeTruthy();
});

it("表格和文档使用各自的读取内容，不误显示栅格信息", async () => {
  vi.spyOn(api, "datasetPreview").mockResolvedValueOnce({ ...vector, kind: "TABLE", geojson: null, columns: ["name"], rows: [{ name: "武汉" }] })
    .mockResolvedValueOnce({ ...vector, kind: "DOCUMENT", geojson: null, text: "文档内容" });
  const { rerender } = render(<MapViewer datasetId="table" />);
  expect(await screen.findByRole("cell", { name: "武汉" })).toBeTruthy();
  rerender(<MapViewer datasetId="document" />);
  expect(await screen.findByText("文档内容")).toBeTruthy();
  expect(screen.queryByRole("cell", { name: "武汉" })).toBeNull();
});

it("多份结果默认只展开两份，其余按需展开且保留原始关联顺序", () => {
  const datasets = Array.from({ length: 4 }, (_, index) => ({ ...dataset, id: `area-${index}`, name: `区域 ${index}` }));
  const { container } = render(<ChatBubble item={{ id: "many", role: "assistant", content: "完成", datasetIds: datasets.map((item) => item.id) }} datasets={datasets} onShowRun={vi.fn()} onReplyToRun={vi.fn()} />);
  expect(container.querySelectorAll(".chat-preview-item")).toHaveLength(2);
  expect(screen.queryByText("本次生成")).toBeNull();
  fireEvent.click(screen.getByRole("button", { name: "查看其余 2 份数据" }));
  expect(screen.getByRole("button", { name: "放大查看 区域 3" })).toBeTruthy();
  expect(container.querySelectorAll(".chat-preview-item")).toHaveLength(4);
  fireEvent.click(screen.getByRole("button", { name: "收起更多结果" }));
  expect(container.querySelectorAll(".chat-preview-item")).toHaveLength(2);
});

it("矢量属性用字段表展示，保留零要素，技术编号和路径默认折叠", async () => {
  vi.spyOn(api, "datasetPreview").mockResolvedValue(vector);
  vi.spyOn(api, "datasetLineage").mockResolvedValue([]);
  render(<DatasetActions dataset={{ ...dataset, format: "shp", schema: { feature_count: 0, fields: { name: "string", area: "float64" }, geometry_type: "Polygon" } }} />);
  fireEvent.click(screen.getByRole("button", { name: "属性" }));
  const dialog = screen.getByRole("dialog", { name: "数据集属性" });
  expect(within(dialog).getByRole("columnheader", { name: "字段名" })).toBeTruthy();
  expect(within(dialog).getByRole("cell", { name: "float64" })).toBeTruthy();
  expect(within(dialog).getByText("Shapefile")).toBeTruthy();
  expect(within(dialog).getByText("要素数量").parentElement?.textContent).toBe("要素数量0");
  expect(within(dialog).getByText("input/area.shp").closest("details")?.open).toBe(false);
  expect(within(dialog).queryByText("栅格尺寸")).toBeNull();
  await within(dialog).findByRole("img", { name: "区域边界地图预览" });
});

it("栅格属性展示尺寸与零值 NoData，不展示无关的要素和字段区域", async () => {
  vi.spyOn(api, "datasetPreview").mockResolvedValue({ ...vector, kind: "RASTER", geojson: null });
  vi.spyOn(api, "datasetLineage").mockResolvedValue([]);
  render(<DatasetActions dataset={{ ...dataset, kind: "RASTER", format: "GeoTIFF", schema: { width: 80, height: 60, bands: 1, resolution: [10, 10], nodata: 0 } }} />);
  fireEvent.click(screen.getByRole("button", { name: "属性" }));
  const dialog = screen.getByRole("dialog", { name: "数据集属性" });
  expect(within(dialog).getByText("80 × 60 像素")).toBeTruthy();
  expect(within(dialog).getByText("NoData").parentElement?.textContent).toBe("NoData0");
  expect(within(dialog).queryByText("要素数量")).toBeNull();
  expect(within(dialog).queryByRole("heading", { name: /字段/ })).toBeNull();
  await act(async () => undefined);
});
