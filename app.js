const CATEGORY_PROFILES = [
  {
    key: "recyclable",
    category: "可回收物",
    label: "纸张、塑料瓶、金属、玻璃等",
    bin: "蓝色可回收物桶",
    tip: "倒空残留液体，简单冲洗并压扁后再投放。",
    steps: ["倒空瓶内残留液体", "取下可分离的瓶盖", "压扁后投入可回收物桶"],
    icon: "./assets/icons/recyclable.png"
  },
  {
    key: "hazardous",
    category: "有害垃圾",
    label: "电池、灯管、过期药品等",
    bin: "红色有害垃圾桶",
    tip: "请保持完整，不要拆解或与其他垃圾混投。",
    steps: ["确认电池没有破损或漏液", "用原包装或纸张单独收纳", "投放至有害垃圾收集点"],
    icon: "./assets/icons/hazardous.png"
  },
  {
    key: "food",
    category: "厨余垃圾",
    label: "果皮菜叶、剩饭剩菜等",
    bin: "绿色厨余垃圾桶",
    tip: "沥干水分后投放，包装袋请另行分类。",
    steps: ["去除塑料袋等外包装", "沥干多余水分", "投入厨余垃圾桶"],
    icon: "./assets/icons/food.png"
  },
  {
    key: "residual",
    category: "其他垃圾",
    label: "污染纸巾、陶瓷、尘土等",
    bin: "黑色其他垃圾桶",
    tip: "已污染且难以回收的纸类应按其他垃圾处理。",
    steps: ["确认纸巾已被污染", "不要与干净纸张混放", "投入其他垃圾桶"],
    icon: "./assets/icons/residual.png"
  }
];

const state = {
  file: null,
  descriptor: null,
  previewUrl: "",
  previewIsObjectUrl: false,
  result: null,
  status: "ready",
  history: [],
  lastAssistant: null,
  toastTimer: null,
  workflowRequestToken: 0,
  answerRequestToken: 0,
  lastServiceMode: "idle"
};

const nodes = {
  body: document.body,
  introLoader: document.querySelector("#introLoader"),
  uploadCard: document.querySelector(".upload-card, .upload-panel"),
  uploadSurface: document.querySelector("#uploadSurface"),
  imageInput: document.querySelector("#imageInput"),
  uploadEmpty: document.querySelector("#uploadEmpty"),
  previewStage: document.querySelector("#previewStage"),
  previewImage: document.querySelector("#previewImage"),
  fileName: document.querySelector("#fileName"),
  fileMeta: document.querySelector("#fileMeta"),
  uploadError: document.querySelector("#uploadError"),
  replaceButton: document.querySelector("#replaceButton"),
  removeButton: document.querySelector("#removeButton"),
  sampleButton: document.querySelector("#sampleButton"),
  classifyButton: document.querySelector("#classifyButton"),
  retryButton: document.querySelector("#retryButton"),
  resultPanel: document.querySelector("#resultPanel"),
  resultEmpty: document.querySelector("#resultEmpty"),
  resultLoading: document.querySelector("#resultLoading"),
  resultError: document.querySelector("#resultError"),
  resultContent: document.querySelector("#resultContent"),
  resultCategoryIcon: document.querySelector("#resultCategoryIcon"),
  categoryText: document.querySelector("#categoryText"),
  itemLabel: document.querySelector("#itemLabel"),
  confidenceRing: document.querySelector("#confidenceRing"),
  confidenceText: document.querySelector("#confidenceText"),
  confidenceBar: document.querySelector("#confidenceBar"),
  confidenceNote: document.querySelector("#confidenceNote"),
  binText: document.querySelector("#binText"),
  tipText: document.querySelector("#tipText"),
  resultSteps: document.querySelector("#resultSteps"),
  modeBadge: document.querySelector("#modeBadge"),
  answerBox: document.querySelector("#answerBox"),
  quickQuestions: [...document.querySelectorAll(".quick-question")],
  questionForm: document.querySelector("#questionForm"),
  questionInput: document.querySelector("#questionInput"),
  questionSubmit: document.querySelector("#questionSubmit"),
  historyList: document.querySelector("#historyList"),
  logList: document.querySelector("#logList"),
  resetButton: document.querySelector("#resetButton"),
  statusMessage: document.querySelector("#statusMessage"),
  toast: document.querySelector("#toast"),
  navigationButtons: [...document.querySelectorAll(".navigation-button")],
  qaModeBadge: document.querySelector("#qaModeBadge")
};

function wait(milliseconds) {
  return new Promise((resolve) => window.setTimeout(resolve, milliseconds));
}

function prefersReducedMotion() {
  return Boolean(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);
}

function invalidateWorkflow() {
  state.workflowRequestToken += 1;
  state.answerRequestToken += 1;
}

function isCurrentWorkflow(workflowToken, descriptor) {
  return state.workflowRequestToken === workflowToken && state.descriptor === descriptor;
}

function isCurrentAnswer(answerToken, result) {
  return state.answerRequestToken === answerToken && state.result === result;
}
function getProfileForClassification(normalized) {
  return CATEGORY_PROFILES.find((candidate) => candidate.key === normalized.key) || null;
}

function renderQaMode(mode) {
  if (!nodes.qaModeBadge) return;
  const labels = {
    online_rag: "在线知识问答",
    online_rag_low_confidence: "在线知识问答",
    offline_rules: "离线规则问答",
    unknown: "无法识别问题",
    fallback: "离线规则问答",
    local: "本地说明"
  };
  nodes.qaModeBadge.textContent = labels[mode] || "问答服务";
  nodes.qaModeBadge.dataset.mode = mode || "idle";
}

function canUseBackendApi() {
  return Boolean(window.fetch);
}

async function readFileBytes(file) {
  if (file && typeof file.arrayBuffer === "function") {
    return file.arrayBuffer();
  }
  throw new Error("UNREADABLE_IMAGE_FILE");
}

async function fetchJson(url, options) {
  const response = await window.fetch(url, options);
  let payload = null;
  try {
    payload = await response.json();
  } catch (error) {
    throw new Error("API_RESPONSE_INVALID");
  }
  if (!response || !response.ok || !payload || payload.ok === false) {
    throw new Error((payload && (payload.message || payload.error)) || "API_REQUEST_FAILED");
  }
  return payload;
}

async function classifyImage({ file, descriptor }) {
  if (!canUseBackendApi() || !file) {
    throw new Error("真实识别服务不可用，请通过 start.bat 启动项目。");
  }

  const filename = (descriptor && descriptor.name) || file.name || "upload";
  const payload = await fetchJson("/api/classify", {
    method: "POST",
    headers: {
      "Content-Type": file.type || (descriptor && descriptor.type) || "application/octet-stream",
      "X-Filename": encodeURIComponent(filename)
    },
    body: await readFileBytes(file)
  });

  if (!payload.result) {
    throw new Error(payload.message || "后端没有返回真实识别结果。");
  }
  return payload.result;
}

async function explainResult(result, question) {
  if (canUseBackendApi() && window.GarbageAppLogic.getConfidenceLevel(result.confidence) !== "low") {
    try {
      const payload = await fetchJson("/api/explain", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          result,
          question: question || "",
          history: state.lastAssistant
            ? {
                category: state.lastAssistant.category,
                explanation: state.lastAssistant.explanation
              }
            : null
        })
      });
      if (payload.assistant) state.lastAssistant = payload.assistant;
      state.lastServiceMode = (payload.service && payload.service.mode) || "unknown";
      renderQaMode(state.lastServiceMode);
      return payload.answer || (payload.assistant && payload.assistant.explanation) || "暂无讲解内容。";
    } catch (error) {
      // Fall through to the local explanation so the UI never dead-ends.
    }
  }

  state.lastServiceMode = "local";
  renderQaMode("local");
  await wait(280);
  if (window.GarbageAppLogic.getConfidenceLevel(result.confidence) === "low") {
    if (!question) return "当前结果置信度较低，暂时无法确认具体类别。请重新拍摄清晰照片后再识别。";
    return `关于“${question}”：当前结果置信度较低，暂时无法确认具体类别，请重新拍摄后再判断。`;
  }
  if (!question) return `识别为${result.category}：${result.tip}`;
  return `关于“${question}”：${result.label}属于${result.category}。${result.tip}`;
}

function setAppStatus(status, message) {
  state.status = status;
  nodes.body.dataset.status = status;
  nodes.statusMessage.textContent = message;
}

function showToast(message, type) {
  window.clearTimeout(state.toastTimer);
  nodes.toast.textContent = message;
  nodes.toast.dataset.type = type || "info";
  nodes.toast.classList.add("is-visible");
  state.toastTimer = window.setTimeout(() => nodes.toast.classList.remove("is-visible"), 3200);
}

function setUploadState(uploadState) {
  if (uploadState === "empty") {
    nodes.uploadCard.dataset.state = "empty";
  } else if (uploadState === "error") {
    nodes.uploadCard.dataset.state = "error";
  } else {
    nodes.uploadCard.dataset.state = "selected";
  }
}

function setQuestionControls(enabled) {
  const isEnabled = Boolean(enabled);
  nodes.questionInput.disabled = !isEnabled;
  nodes.questionSubmit.disabled = !isEnabled;
  nodes.quickQuestions.forEach((button) => {
    button.disabled = !isEnabled;
  });
}

function setQuestionBusy(isBusy) {
  nodes.questionInput.disabled = isBusy || !state.result;
  nodes.questionSubmit.disabled = isBusy || !state.result;
  nodes.quickQuestions.forEach((button) => {
    button.disabled = isBusy || !state.result;
  });
  nodes.questionForm.setAttribute("aria-busy", String(isBusy));
}

function setRecognitionButtonState(buttonState) {
  const labels = {
    initial: "开始识别",
    analyzing: "正在分析…",
    repeat: "再次识别"
  };
  nodes.classifyButton.textContent = labels[buttonState];
}

function setRecognitionBusy(isBusy) {
  nodes.classifyButton.disabled = isBusy || !state.descriptor;
  nodes.retryButton.disabled = isBusy;
  nodes.classifyButton.setAttribute("aria-busy", String(isBusy));
  nodes.resultPanel.setAttribute("aria-busy", String(isBusy));
  if (isBusy) setRecognitionButtonState("analyzing");
}

function setResultState(activeState) {
  nodes.resultEmpty.hidden = activeState !== "empty";
  nodes.resultLoading.hidden = activeState !== "loading";
  nodes.resultError.hidden = activeState !== "error";
  nodes.resultContent.hidden = activeState !== "content";
  nodes.resultPanel.setAttribute("aria-busy", String(activeState === "loading"));
}

function renderEmptyResult() {
  setResultState("empty");
  nodes.resultPanel.dataset.state = "empty";
  nodes.modeBadge.textContent = "等待识别";
  nodes.resultPanel.classList.remove("is-low-confidence");
}

function renderLoadingResult() {
  setResultState("loading");
  nodes.resultPanel.dataset.state = "loading";
  nodes.modeBadge.textContent = "正在识别";
  nodes.resultPanel.classList.remove("is-low-confidence");
}

function renderErrorResult() {
  setResultState("error");
  nodes.resultPanel.dataset.state = "error";
  nodes.modeBadge.textContent = "识别失败";
  nodes.resultPanel.classList.remove("is-low-confidence");
}

function renderResult(result) {
  const confidencePercent = Math.round(result.confidence * 100);
  const confidenceLevel = window.GarbageAppLogic.getConfidenceLevel(result.confidence);
  const isLowConfidence = confidenceLevel === "low";
  const isMediumConfidence = confidenceLevel === "medium";

  setResultState("content");
  nodes.resultPanel.dataset.state = "success";
  const displaySteps = isLowConfidence
    ? ["换一个角度重新拍摄", "保证光线充足、避免阴影", "让物品完整居中并占据画面主体"]
    : result.steps;
  nodes.modeBadge.textContent = isLowConfidence ? "待确认" : isMediumConfidence ? "需确认" : "识别完成";
  nodes.resultCategoryIcon.src = result.icon;
  nodes.resultCategoryIcon.alt = `${result.category}图标`;
  nodes.categoryText.textContent = isLowConfidence ? `可能是${result.category}` : result.category;
  nodes.itemLabel.textContent = isLowConfidence ? `${result.label}（待确认）` : isMediumConfidence ? `${result.label}（需确认）` : result.label;
  nodes.binText.textContent = isLowConfidence ? "请确认物品类别后再投放" : result.bin;
  nodes.tipText.textContent = isLowConfidence ? "请重新拍摄清晰照片后再识别。" : result.tip;
  nodes.confidenceText.textContent = `${confidencePercent}%`;
  nodes.confidenceBar.style.width = `${confidencePercent}%`;
  nodes.confidenceRing.style.setProperty("--confidence", `${confidencePercent}%`);
  nodes.confidenceRing.setAttribute("aria-label", `识别置信度 ${confidencePercent}%`);
  nodes.confidenceRing.setAttribute("aria-valuenow", String(confidencePercent));
  nodes.confidenceRing.dataset.level = confidenceLevel;
  nodes.resultPanel.dataset.category = result.key;
  nodes.resultPanel.classList.toggle("is-low-confidence", isLowConfidence);
  nodes.confidenceRing.classList.toggle("is-low-confidence", isLowConfidence);
  nodes.confidenceNote.textContent = isLowConfidence
    ? "图片信息有限，建议换个角度重新拍摄"
    : isMediumConfidence
      ? "识别置信度中等，建议结合实物确认后再投放。"
      : "图片清晰时可获得更可靠的分类建议。";
  nodes.resultSteps.replaceChildren(
    ...displaySteps.map((step) => {
      const item = document.createElement("li");
      item.textContent = step;
      return item;
    })
  );
}

function formatBytes(size) {
  if (!Number.isFinite(size) || size <= 0) return "0 KB";
  if (size >= 1024 * 1024) return `${(size / (1024 * 1024)).toFixed(1)} MB`;
  return `${Math.max(1, Math.round(size / 1024))} KB`;
}

function formatFileType(descriptor) {
  if (descriptor.sample) return "示例图片";
  const fileTypes = {
    "image/jpeg": "JPG 图片",
    "image/png": "PNG 图片",
    "image/webp": "WEBP 图片"
  };
  return fileTypes[descriptor.type] || "图片";
}

function clearUploadError() {
  nodes.uploadError.textContent = "";
  nodes.uploadError.hidden = true;
  setUploadState(state.descriptor ? "selected" : "empty");
}

function releasePreviewUrl() {
  const isUsedByHistory = state.history.some((record) => record.thumbnail === state.previewUrl);
  if (state.previewIsObjectUrl && state.previewUrl && !isUsedByHistory) URL.revokeObjectURL(state.previewUrl);
}

function revokeDroppedHistoryUrls(droppedRecords) {
  const urls = new Set(droppedRecords.map((record) => record.thumbnail));
  urls.forEach((url) => {
    const retained = state.history.some((record) => record.thumbnail === url) || state.previewUrl === url;
    if (typeof url === "string" && url.startsWith("blob:") && !retained) URL.revokeObjectURL(url);
  });
}

function clearCurrentResult() {
  state.result = null;
  state.lastAssistant = null;
  setQuestionControls(false);
  nodes.questionInput.value = "";
  nodes.answerBox.dataset.state = "idle";
  nodes.answerBox.textContent = "完成识别后，可在这里查看处理建议并继续追问。";
  renderEmptyResult();
}

function renderPreview(descriptor, previewUrl) {
  nodes.previewImage.src = previewUrl;
  nodes.previewStage.hidden = false;
  nodes.uploadEmpty.hidden = true;
  nodes.fileName.textContent = descriptor.name;
  nodes.fileMeta.textContent = `${formatFileType(descriptor)} · ${formatBytes(descriptor.size)}`;
  nodes.removeButton.disabled = false;
  setUploadState("selected");
}

function handleSelectedFile(file) {
  const validation = window.GarbageAppLogic.validateImage(file);
  if (!validation.valid) {
    nodes.imageInput.value = "";
    nodes.uploadError.textContent = validation.message;
    nodes.uploadError.hidden = false;
    setUploadState(state.descriptor ? "selected" : "error");
    setAppStatus("error", validation.message);
    return false;
  }

  invalidateWorkflow();
  releasePreviewUrl();
  state.file = file;
  state.descriptor = { name: file.name, type: file.type, size: file.size };
  state.previewUrl = URL.createObjectURL(file);
  state.previewIsObjectUrl = true;
  renderPreview(state.descriptor, state.previewUrl);
  clearUploadError();
  clearCurrentResult();
  setRecognitionButtonState("initial");
  setRecognitionBusy(false);
  setAppStatus("ready", "图片已准备好，可以开始识别。");
  return true;
}

async function useSampleImage() {
  if (typeof window.fetch !== "function") {
    showToast("示例图片加载失败，请直接上传图片。", "error");
    setAppStatus("error", "示例图片加载失败，请直接上传图片。");
    return;
  }
  try {
    const response = await window.fetch("./demo_samples/sample_fruit_scraps.png");
    if (!response || !response.ok) throw new Error("SAMPLE_NOT_FOUND");
    const blob = await response.blob();
    const sampleFile = new File([blob], "sample_fruit_scraps.png", { type: "image/png" });
    handleSelectedFile(sampleFile);
  } catch (error) {
    showToast("示例图片加载失败，请直接上传图片。", "error");
    setAppStatus("error", "示例图片加载失败，请直接上传图片。");
  }
}

function removeCurrentImage() {
  invalidateWorkflow();
  releasePreviewUrl();
  state.file = null;
  state.descriptor = null;
  state.previewUrl = "";
  state.previewIsObjectUrl = false;
  nodes.imageInput.value = "";
  nodes.previewImage.removeAttribute("src");
  nodes.previewStage.hidden = true;
  nodes.uploadEmpty.hidden = false;
  nodes.fileName.textContent = "尚未选择图片";
  nodes.fileMeta.textContent = "支持 JPG、PNG、WEBP，最大 10MB";
  nodes.removeButton.disabled = true;
  clearUploadError();
  clearCurrentResult();
  setRecognitionButtonState("initial");
  setRecognitionBusy(false);
  setAppStatus("ready", "当前图片已移除。");
}

function addHistory(result) {
  state.history.unshift({
    label: result.label,
    category: result.category,
    confidence: result.confidence,
    time: new Date().toLocaleTimeString("zh-CN", { hour: "2-digit", minute: "2-digit" }),
    thumbnail: state.previewUrl,
    icon: result.icon
  });
  const droppedRecords = state.history.slice(5);
  state.history = state.history.slice(0, 5);
  revokeDroppedHistoryUrls(droppedRecords);
  renderHistory();
}

function renderHistory() {
  const target = nodes.logList || nodes.historyList;
  if (!state.history.length) {
    const empty = document.createElement("p");
    empty.className = "log-empty";
    empty.textContent = "暂无识别记录，完成识别后会显示在这里。";
    target.replaceChildren(empty);
    return;
  }

  target.replaceChildren(
    ...state.history.map((record) => {
      const item = document.createElement("article");
      const thumbnail = document.createElement("img");
      const details = document.createElement("div");
      const title = document.createElement("strong");
      const meta = document.createElement("small");
      const confidence = document.createElement("span");
      item.className = "log-item";
      thumbnail.className = "history-thumbnail";
      thumbnail.src = record.thumbnail || record.icon;
      thumbnail.alt = `${record.label}缩略图`;
      title.textContent = record.label;
      meta.textContent = `${record.category} · ${record.time}`;
      confidence.textContent = `${Math.round(record.confidence * 100)}%`;
      details.append(title, meta);
      item.append(thumbnail, details, confidence);
      return item;
    })
  );
}

async function renderInitialExplanation(result, workflowToken, descriptor) {
  const answerToken = state.answerRequestToken;
  nodes.answerBox.dataset.state = "loading";
  nodes.answerBox.textContent = "正在生成处理建议...";
  try {
    const answer = await explainResult(result, "");
    if (!isCurrentWorkflow(workflowToken, descriptor) || !isCurrentAnswer(answerToken, result)) return;
    nodes.answerBox.textContent = answer;
    nodes.answerBox.dataset.state = "ready";
  } catch (error) {
    if (!isCurrentWorkflow(workflowToken, descriptor) || !isCurrentAnswer(answerToken, result)) return;
    nodes.answerBox.dataset.state = "error";
    nodes.answerBox.textContent = "分类结果已生成，暂时无法补充说明。";
  } finally {
    if (isCurrentWorkflow(workflowToken, descriptor) && isCurrentAnswer(answerToken, result)) {
      setQuestionControls(true);
    }
  }
}

async function runClassification() {
  if (!state.descriptor) {
    const message = "请先上传图片或使用示例图片。";
    nodes.answerBox.textContent = message;
    showToast(message, "error");
    setAppStatus("error", message);
    return;
  }

  state.workflowRequestToken += 1;
  state.answerRequestToken += 1;
  const workflowToken = state.workflowRequestToken;
  const descriptor = state.descriptor;
  setRecognitionBusy(true);
  setQuestionControls(false);
  renderLoadingResult();
  setAppStatus("analyzing", "正在分析图片，请稍候。");
  try {
    const classified = await classifyImage({ file: state.file, descriptor });
    if (!isCurrentWorkflow(workflowToken, descriptor)) return;
    const normalized = window.GarbageAppLogic.normalizeClassification(classified);
    if (!normalized.valid) throw new Error(normalized.error);
    const profile = getProfileForClassification(normalized);
    if (!profile) throw new Error("INVALID_CLASSIFICATION_RESULT");
    const result = {
      ...profile,
      confidence: normalized.confidence,
      key: profile.key,
      category: profile.category,
      icon: profile.icon,
      label: normalized.label || profile.label,
      bin: normalized.bin || profile.bin,
      tip: normalized.tip || profile.tip,
      steps: normalized.steps.length ? normalized.steps : profile.steps
    };

    state.result = result;
    state.lastAssistant = null;
    renderResult(result);
    if (window.GarbageAppLogic.getConfidenceLevel(result.confidence) !== "low") addHistory(result);
    setAppStatus("success", "识别完成，正在生成分类说明。");
    showToast("识别完成", "success");
    await renderInitialExplanation(result, workflowToken, descriptor);
    if (!isCurrentWorkflow(workflowToken, descriptor)) return;
  } catch (error) {
    if (!isCurrentWorkflow(workflowToken, descriptor)) return;
    state.result = null;
    setQuestionControls(false);
    renderErrorResult();
    const message = error instanceof Error ? error.message : "识别未完成，请重试。";
    setAppStatus("error", message);
    showToast(message, "error");
  } finally {
    if (isCurrentWorkflow(workflowToken, descriptor)) {
      setRecognitionButtonState("repeat");
      setRecognitionBusy(false);
    }
  }
}

async function handleQuickQuestion(question) {
  if (!state.result) {
    const message = "请先完成一次图片识别。";
    nodes.answerBox.textContent = message;
    showToast(message, "error");
    return;
  }

  state.answerRequestToken += 1;
  const answerToken = state.answerRequestToken;
  const result = state.result;
  setQuestionBusy(true);
  nodes.answerBox.dataset.state = "loading";
  nodes.answerBox.textContent = "正在生成回答...";
  try {
    const answer = await explainResult(result, question);
    if (!isCurrentAnswer(answerToken, result)) return;
    nodes.answerBox.textContent = answer;
    nodes.answerBox.dataset.state = "ready";
    nodes.questionInput.value = "";
    setAppStatus("success", "说明已更新。");
  } catch (error) {
    if (!isCurrentAnswer(answerToken, result)) return;
    nodes.answerBox.dataset.state = "error";
    nodes.answerBox.textContent = "暂时无法生成说明，请稍后重试。";
    showToast("说明生成失败，请重试。", "error");
  } finally {
    if (isCurrentAnswer(answerToken, result)) setQuestionBusy(false);
  }
}

function resetApp() {
  removeCurrentImage();
  setAppStatus("ready", "当前识别已清空，历史记录已保留。");
  showToast("当前识别已清空", "info");
}

function handleNavigation(index, event) {
  const targets = [document.querySelector("#recognize"), document.querySelector("#guide"), document.querySelector("#history")];
  const target = targets[index];
  if (!target) return;
  nodes.navigationButtons.forEach((button, buttonIndex) => {
    const active = buttonIndex === index;
    button.classList.toggle("is-active", active);
    if (active) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  });
  target.tabIndex = -1;
  target.scrollIntoView({ behavior: prefersReducedMotion() ? "auto" : "smooth", block: "start" });
  if (event?.detail === 0) target.focus({ preventScroll: true });
}

function initializeLucide() {
  if (window.lucide && typeof window.lucide.createIcons === "function") window.lucide.createIcons();
}

function hideLoader() {
  window.setTimeout(() => nodes.introLoader.classList.add("is-hidden"), prefersReducedMotion() ? 0 : 850);
}

function initializeApp() {
  renderEmptyResult();
  renderHistory();
  clearUploadError();
  setQuestionControls(false);
  nodes.removeButton.disabled = true;
  setRecognitionButtonState("initial");
  setRecognitionBusy(false);
  setAppStatus("ready", "应用已就绪。");

  nodes.imageInput.addEventListener("change", (event) => {
    const [file] = event.target.files;
    if (file) handleSelectedFile(file);
  });
  nodes.uploadSurface.addEventListener("dragover", (event) => {
    event.preventDefault();
    nodes.uploadSurface.classList.add("is-over");
  });
  nodes.uploadSurface.addEventListener("dragleave", () => nodes.uploadSurface.classList.remove("is-over"));
  nodes.uploadSurface.addEventListener("drop", (event) => {
    event.preventDefault();
    nodes.uploadSurface.classList.remove("is-over");
    const [file] = event.dataTransfer.files;
    if (file) handleSelectedFile(file);
  });
  nodes.replaceButton.addEventListener("click", () => nodes.imageInput.click());
  nodes.removeButton.addEventListener("click", removeCurrentImage);
  nodes.sampleButton.addEventListener("click", useSampleImage);
  nodes.classifyButton.addEventListener("click", runClassification);
  nodes.retryButton.addEventListener("click", runClassification);
  nodes.resetButton.addEventListener("click", resetApp);
  nodes.quickQuestions.forEach((button) => {
    button.addEventListener("click", () => handleQuickQuestion(button.textContent.trim()));
  });
  nodes.questionForm.addEventListener("submit", (event) => {
    event.preventDefault();
    const question = nodes.questionInput.value.trim();
    if (question) handleQuickQuestion(question);
  });
  nodes.navigationButtons.forEach((button, index) => {
    button.addEventListener("click", (event) => handleNavigation(index, event));
  });
  initializeLucide();
  hideLoader();
}

initializeApp();
