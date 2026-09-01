import {
  consumeEventStream,
  deleteThread,
  editMessageBranch,
  loadConversation,
  listThreads,
  regenerateMessageBranch,
  sendMessage,
} from "/api.js";
import { renderMarkdown } from "/markdown.js";

const form = document.querySelector("#chat-form");
const input = document.querySelector("#message-input");
const messages = document.querySelector("#messages");
const sendButton = document.querySelector("#send-button");
const newChatButton = document.querySelector("#new-chat-button");
const historyButton = document.querySelector("#history-button");
const historyDialog = document.querySelector("#history-dialog");
const historyCloseButton = document.querySelector("#history-close-button");
const threadList = document.querySelector("#thread-list");
const chatMenuContainer = document.querySelector("#chat-menu-container");
const chatMenuButton = document.querySelector("#chat-menu-button");
const chatMenu = document.querySelector("#chat-menu");
const deleteChatButton = document.querySelector("#delete-chat-button");
const threadStorageKey = "langgraph-chat-thread-id";
const checkpointStoragePrefix = "langgraph-chat-checkpoint:";
let followOutput = true;
let scrollFrame = null;
let touchStartY = null;
let lastScrollTop = messages.scrollTop;
let historyLoadVersion = 0;
let activeCheckpointId = null;
let currentHistory = { messages: [] };
let deferredHistoryCheckpoint = null;
let busy = false;
let activeRequestController = null;
const deferredMarkdownRenders = new Set();

function createThreadId() {
  if (window.crypto?.randomUUID) return window.crypto.randomUUID();
  return `${Date.now()}-${Math.random().toString(36).slice(2)}`;
}

function readThreadId() {
  try {
    return localStorage.getItem(threadStorageKey) || createThreadId();
  } catch (_) {
    return createThreadId();
  }
}

function saveThreadId(value) {
  try {
    localStorage.setItem(threadStorageKey, value);
  } catch (_) {
    // In-memory continuity remains available when storage is disabled.
  }
}

let threadId = readThreadId();
saveThreadId(threadId);

function readCheckpointId() {
  try {
    return localStorage.getItem(`${checkpointStoragePrefix}${threadId}`);
  } catch (_) {
    return null;
  }
}

function saveCheckpointId(value) {
  activeCheckpointId = value || null;
  try {
    const key = `${checkpointStoragePrefix}${threadId}`;
    if (activeCheckpointId) localStorage.setItem(key, activeCheckpointId);
    else localStorage.removeItem(key);
  } catch (_) {
    // The in-memory branch selection still works without storage.
  }
}

function setBusy(value) {
  busy = value;
  const canStop = value && activeRequestController !== null;
  sendButton.disabled = value && !canStop;
  sendButton.textContent = canStop ? "■" : "↑";
  sendButton.dataset.mode = canStop ? "stop" : "send";
  sendButton.setAttribute("aria-label", canStop ? "Stop generation" : "Send message");
  newChatButton.disabled = value;
  historyButton.disabled = value;
  chatMenuButton.disabled = value;
  deleteChatButton.disabled = value || currentHistory.messages.length === 0;
  document.querySelectorAll(".message-action").forEach((button) => {
    button.disabled = value || button.dataset.unavailable === "true";
  });
}

function closeChatMenu() {
  chatMenu.hidden = true;
  chatMenuButton.setAttribute("aria-expanded", "false");
}

function toggleChatMenu() {
  const willOpen = chatMenu.hidden;
  chatMenu.hidden = !willOpen;
  chatMenuButton.setAttribute("aria-expanded", String(willOpen));
  if (willOpen && !deleteChatButton.disabled) deleteChatButton.focus();
}

function beginCancellableRequest(cancellable = true) {
  const controller = new AbortController();
  if (cancellable) activeRequestController = controller;
  setBusy(true);
  return controller;
}

function clearCancellableRequest(controller) {
  if (activeRequestController === controller) {
    activeRequestController = null;
    setBusy(busy);
  }
}

activeCheckpointId = readCheckpointId();

function isAtBottom() {
  return messages.scrollHeight - messages.scrollTop - messages.clientHeight <= 2;
}

function scrollToBottomIfFollowing() {
  if (!followOutput || scrollFrame !== null) return;
  scrollFrame = requestAnimationFrame(() => {
    scrollFrame = null;
    if (followOutput) messages.scrollTop = messages.scrollHeight;
  });
}

function stopFollowingOutput() {
  followOutput = false;
  if (scrollFrame !== null) {
    cancelAnimationFrame(scrollFrame);
    scrollFrame = null;
  }
}

messages.addEventListener("scroll", () => {
  const scrollingDown = messages.scrollTop >= lastScrollTop;
  if (isAtBottom() && (followOutput || scrollingDown)) {
    const wasFollowing = followOutput;
    followOutput = true;
    if (!wasFollowing) {
      [...deferredMarkdownRenders].forEach((render) => render());
      if (deferredHistoryCheckpoint && !busy) {
        const checkpointToLoad = deferredHistoryCheckpoint;
        deferredHistoryCheckpoint = null;
        queueMicrotask(() => loadHistory(checkpointToLoad));
      }
    }
  } else {
    followOutput = false;
  }
  lastScrollTop = messages.scrollTop;
});

messages.addEventListener("wheel", (event) => {
  if (event.deltaY < 0 && messages.scrollTop > 0) stopFollowingOutput();
}, { passive: true });

messages.addEventListener("touchstart", (event) => {
  touchStartY = event.touches[0]?.clientY ?? null;
}, { passive: true });

messages.addEventListener("touchmove", (event) => {
  const currentY = event.touches[0]?.clientY;
  if (
    touchStartY !== null
    && currentY !== undefined
    && currentY > touchStartY + 4
    && messages.scrollTop > 0
  ) {
    stopFollowingOutput();
  }
  touchStartY = currentY ?? null;
}, { passive: true });

messages.addEventListener("touchend", () => {
  touchStartY = null;
}, { passive: true });

function createActionButton(label, title, onClick, unavailable = false) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "message-action";
  button.textContent = label;
  button.title = title;
  button.setAttribute("aria-label", title);
  button.dataset.unavailable = String(unavailable);
  button.disabled = busy || unavailable;
  button.addEventListener("click", onClick);
  return button;
}

function buildMessageActions(historyMessage, row, bubble) {
  const actions = document.createElement("div");
  actions.className = "message-actions";
  const variants = historyMessage.variants || [];
  const activeVariant = historyMessage.active_variant || 0;

  if (variants.length > 1) {
    actions.classList.add("has-variants");
    actions.append(
      createActionButton("‹", "Previous branch", () => {
        loadHistory(variants[activeVariant - 1].leaf_checkpoint_id);
      }, activeVariant === 0),
    );
    const count = document.createElement("span");
    count.className = "variant-count";
    count.textContent = `${activeVariant + 1} / ${variants.length}`;
    actions.append(count);
    actions.append(
      createActionButton("›", "Next branch", () => {
        loadHistory(variants[activeVariant + 1].leaf_checkpoint_id);
      }, activeVariant === variants.length - 1),
    );
  }

  actions.append(
    createActionButton("Edit", `Edit ${historyMessage.role} message`, () => {
      beginEdit(historyMessage, row, bubble);
    }),
  );
  if (historyMessage.role === "assistant") {
    actions.append(
      createActionButton("Retry", "Regenerate response", () => {
        regenerateMessage(historyMessage);
      }),
    );
  }
  return actions;
}

function renderMessageContent(bubble, role, content) {
  bubble.className = `message ${role} markdown`;
  renderMarkdown(bubble, content);
}

function addMessage(text, role, historyMessage = null) {
  document.querySelector("#empty-state")?.remove();
  const row = document.createElement("div");
  const bubble = document.createElement("div");
  row.className = `message-row ${role}-row`;
  renderMessageContent(bubble, role, text);
  row.appendChild(bubble);
  if (historyMessage) {
    row.appendChild(buildMessageActions(historyMessage, row, bubble));
    bubble.addEventListener("dblclick", (event) => {
      if (event.target.closest("a") || row.classList.contains("editing") || busy) return;
      event.preventDefault();
      beginEdit(historyMessage, row, bubble);
    });
  }
  messages.appendChild(row);
  scrollToBottomIfFollowing();
  return bubble;
}

function friendlyErrorMessage(error) {
  const message = String(error?.message || "");
  if (/failed to fetch|networkerror|load failed|fetch resource/i.test(message)) {
    return "Could not reach the server.";
  }
  return message || "The request could not be completed.";
}

function showRequestError(error, retry) {
  messages.querySelectorAll(".request-error-row").forEach((row) => row.remove());
  const bubble = addMessage(friendlyErrorMessage(error), "assistant");
  const row = bubble.closest(".message-row");
  row.classList.add("request-error-row");
  bubble.classList.add("request-error");

  const actions = document.createElement("div");
  actions.className = "message-actions has-variants";
  actions.append(
    createActionButton("Retry", "Retry request", () => {
      row.remove();
      retry();
    }),
  );
  row.append(actions);
  followOutput = true;
  scrollToBottomIfFollowing();
}

function beginEdit(historyMessage, row, bubble) {
  const actions = row.querySelector(":scope > .message-actions");
  if (!actions || row.classList.contains("editing") || busy) return;

  const editor = document.createElement("textarea");
  editor.className = "edit-input";
  editor.value = historyMessage.content;
  editor.maxLength = 10000;
  row.classList.add("editing");
  bubble.className = `message ${historyMessage.role} editing`;
  bubble.replaceChildren(editor);

  function resizeEditor() {
    const maximumHeight = 280;
    editor.style.height = "auto";
    editor.style.height = `${Math.min(editor.scrollHeight, maximumHeight)}px`;
    editor.style.overflowY = editor.scrollHeight > maximumHeight ? "auto" : "hidden";
  }

  function saveEdit() {
    const content = editor.value.trim();
    if (content) editMessage(historyMessage, content);
  }

  function cancelEdit() {
    row.classList.remove("editing");
    renderMessageContent(bubble, historyMessage.role, historyMessage.content);
    editActions.replaceWith(buildMessageActions(historyMessage, row, bubble));
  }

  const editActions = document.createElement("div");
  editActions.className = "message-actions has-variants";
  editActions.append(
    createActionButton("Save", "Save edit as a new branch", saveEdit),
    createActionButton("Cancel", "Cancel edit", cancelEdit),
  );
  actions.replaceWith(editActions);
  editor.addEventListener("input", resizeEditor);
  editor.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      event.preventDefault();
      cancelEdit();
      return;
    }
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      saveEdit();
    }
  });
  resizeEditor();
  editor.focus();
  editor.setSelectionRange(editor.value.length, editor.value.length);
}

function showEmptyState() {
  const empty = document.createElement("div");
  const title = document.createElement("strong");
  empty.className = "empty";
  empty.id = "empty-state";
  title.textContent = "What can I help with?";
  empty.append(title, document.createTextNode("Send a message to your LangGraph agent."));
  messages.replaceChildren(empty);
  followOutput = true;
  lastScrollTop = 0;
  messages.scrollTop = 0;
}

function showThreadListStatus(message) {
  const status = document.createElement("div");
  status.className = "thread-list-status";
  status.textContent = message;
  threadList.replaceChildren(status);
}

function showThreadListError(error) {
  const status = document.createElement("div");
  const retry = document.createElement("button");
  status.className = "thread-list-status";
  status.append(document.createTextNode(friendlyErrorMessage(error)));
  retry.type = "button";
  retry.className = "thread-list-retry";
  retry.textContent = "Retry";
  retry.addEventListener("click", openHistory);
  status.append(retry);
  threadList.replaceChildren(status);
}

async function switchThread(selectedThreadId) {
  historyDialog.close();
  historyLoadVersion += 1;
  threadId = selectedThreadId;
  saveThreadId(threadId);
  activeCheckpointId = readCheckpointId();
  currentHistory = { messages: [] };
  deferredHistoryCheckpoint = null;
  deferredMarkdownRenders.clear();
  followOutput = true;
  showEmptyState();
  await loadHistory(activeCheckpointId);
}

async function openHistory() {
  showThreadListStatus("Loading…");
  if (!historyDialog.open) historyDialog.showModal();
  historyButton.disabled = true;
  try {
    const threadIds = await listThreads();
    if (threadIds.length === 0) {
      showThreadListStatus("No saved conversations yet.");
      return;
    }

    const fragment = document.createDocumentFragment();
    threadIds.forEach((savedThreadId) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "thread-item";
      button.textContent = savedThreadId;
      button.setAttribute("aria-current", String(savedThreadId === threadId));
      button.addEventListener("click", () => switchThread(savedThreadId));
      fragment.append(button);
    });
    threadList.replaceChildren(fragment);
  } catch (error) {
    showThreadListError(error);
  } finally {
    historyButton.disabled = busy;
  }
}

async function deleteCurrentChat() {
  closeChatMenu();
  const confirmed = window.confirm(
    `Delete chat ${threadId}? This removes all of its branches and cannot be undone.`,
  );
  if (!confirmed) {
    chatMenuButton.focus();
    return;
  }

  const deletedThreadId = threadId;
  setBusy(true);
  try {
    await deleteThread(deletedThreadId);
    historyLoadVersion += 1;
    saveCheckpointId(null);
    threadId = createThreadId();
    saveThreadId(threadId);
    activeCheckpointId = null;
    currentHistory = { messages: [] };
    deferredHistoryCheckpoint = null;
    deferredMarkdownRenders.clear();
    showEmptyState();
  } catch (error) {
    showRequestError(error, deleteCurrentChat);
  } finally {
    setBusy(false);
    input.focus();
  }
}

function renderConversation(history, forceBottom = false) {
  const previousScrollTop = messages.scrollTop;
  const shouldFollow = forceBottom || followOutput;
  currentHistory = history;
  if (history.messages.length === 0) {
    showEmptyState();
    return;
  }

  messages.replaceChildren();
  history.messages.forEach((historyMessage) => {
    addMessage(historyMessage.content, historyMessage.role, historyMessage);
  });

  followOutput = shouldFollow;
  requestAnimationFrame(() => {
    messages.scrollTop = shouldFollow ? messages.scrollHeight : previousScrollTop;
    lastScrollTop = messages.scrollTop;
  });
}

function restoreConversationAfterFailure(previousCheckpoint) {
  saveCheckpointId(previousCheckpoint);
  deferredHistoryCheckpoint = null;
  deferredMarkdownRenders.clear();
  followOutput = true;
  renderConversation(currentHistory, true);
}

async function loadHistory(requestedCheckpoint = activeCheckpointId) {
  const loadVersion = ++historyLoadVersion;
  const loadingThreadId = threadId;
  const isInitialLoad = currentHistory.messages.length === 0;
  setBusy(true);

  try {
    let history;
    try {
      history = await loadConversation(loadingThreadId, requestedCheckpoint);
    } catch (error) {
      if (!requestedCheckpoint || error.status !== 404) throw error;
      saveCheckpointId(null);
      history = await loadConversation(loadingThreadId);
    }
    if (loadVersion !== historyLoadVersion) return;
    saveCheckpointId(history.checkpoint_id);
    deferredHistoryCheckpoint = null;
    renderConversation(history, isInitialLoad);
  } catch (error) {
    if (loadVersion === historyLoadVersion) {
      showRequestError(error, () => loadHistory(requestedCheckpoint));
    }
  } finally {
    if (loadVersion === historyLoadVersion) {
      setBusy(false);
      input.focus();
    }
  }
}

function createStreamingRenderer(bubble) {
  let assistantText = "";
  let markdownFrame = null;

  function renderAssistant() {
    if (!followOutput) {
      deferredMarkdownRenders.add(renderAssistant);
      return;
    }
    deferredMarkdownRenders.delete(renderAssistant);
    renderMarkdown(bubble, assistantText);
    scrollToBottomIfFollowing();
  }

  return (token) => {
    assistantText += token;
    if (markdownFrame !== null) return;
    markdownFrame = requestAnimationFrame(() => {
      markdownFrame = null;
      renderAssistant();
    });
  };
}

function renderBranchPreview(prefix, replacement, expectAssistant) {
  messages.replaceChildren();
  prefix.forEach((historyMessage) => {
    addMessage(historyMessage.content, historyMessage.role, historyMessage);
  });
  if (replacement) addMessage(replacement.content, replacement.role);
  followOutput = true;
  const assistantBubble = expectAssistant ? addMessage("", "assistant") : null;
  scrollToBottomIfFollowing();
  return assistantBubble;
}

async function finishBranchOperation(newCheckpoint) {
  saveCheckpointId(newCheckpoint);
  if (followOutput) {
    await loadHistory(newCheckpoint);
  } else {
    deferredHistoryCheckpoint = newCheckpoint;
    setBusy(false);
  }
}

async function editMessage(historyMessage, content) {
  const messageIndex = currentHistory.messages.findIndex(
    (message) => message.checkpoint_id === historyMessage.checkpoint_id,
  );
  if (messageIndex < 0) return;
  const previousCheckpoint = activeCheckpointId;
  const controller = beginCancellableRequest(false);
  renderBranchPreview(
    currentHistory.messages.slice(0, messageIndex),
    { role: historyMessage.role, content },
    false,
  );

  try {
    const response = await editMessageBranch(
      threadId,
      historyMessage.checkpoint_id,
      content,
      controller.signal,
    );
    const newCheckpoint = await consumeEventStream(response, () => {});
    clearCancellableRequest(controller);
    await finishBranchOperation(newCheckpoint);
  } catch (error) {
    clearCancellableRequest(controller);
    restoreConversationAfterFailure(previousCheckpoint);
    if (!controller.signal.aborted) {
      showRequestError(error, () => editMessage(historyMessage, content));
    }
  } finally {
    clearCancellableRequest(controller);
    setBusy(false);
    input.focus();
  }
}

async function regenerateMessage(historyMessage) {
  const messageIndex = currentHistory.messages.findIndex(
    (message) => message.checkpoint_id === historyMessage.checkpoint_id,
  );
  if (messageIndex < 0) return;
  const previousCheckpoint = activeCheckpointId;
  const controller = beginCancellableRequest();
  const assistantBubble = renderBranchPreview(
    currentHistory.messages.slice(0, messageIndex),
    null,
    true,
  );

  try {
    const response = await regenerateMessageBranch(
      threadId,
      historyMessage.checkpoint_id,
      controller.signal,
    );
    const newCheckpoint = await consumeEventStream(
      response,
      createStreamingRenderer(assistantBubble),
    );
    clearCancellableRequest(controller);
    await finishBranchOperation(newCheckpoint);
  } catch (error) {
    clearCancellableRequest(controller);
    restoreConversationAfterFailure(previousCheckpoint);
    if (!controller.signal.aborted) {
      showRequestError(error, () => regenerateMessage(historyMessage));
    }
  } finally {
    clearCancellableRequest(controller);
    setBusy(false);
    input.focus();
  }
}

async function submitChatMessage(message, parentCheckpoint) {
  const previousCheckpoint = parentCheckpoint;
  followOutput = true;
  addMessage(message, "user");
  const controller = beginCancellableRequest();
  const assistantBubble = addMessage("", "assistant");

  try {
    const response = await sendMessage(
      threadId,
      parentCheckpoint,
      message,
      controller.signal,
    );
    const newCheckpoint = await consumeEventStream(
      response,
      createStreamingRenderer(assistantBubble),
    );
    clearCancellableRequest(controller);
    await finishBranchOperation(newCheckpoint);
  } catch (error) {
    clearCancellableRequest(controller);
    restoreConversationAfterFailure(previousCheckpoint);
    if (!controller.signal.aborted) {
      showRequestError(error, () => submitChatMessage(message, parentCheckpoint));
    }
  } finally {
    clearCancellableRequest(controller);
    setBusy(false);
    input.focus();
  }
}

function resizeInput() {
  input.style.height = "auto";
  input.style.height = `${Math.min(input.scrollHeight, 160)}px`;
}

input.addEventListener("input", resizeInput);
input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    form.requestSubmit();
  }
});

historyButton.addEventListener("click", openHistory);
historyCloseButton.addEventListener("click", () => historyDialog.close());
historyDialog.addEventListener("click", (event) => {
  if (event.target === historyDialog) historyDialog.close();
});
chatMenuButton.addEventListener("click", (event) => {
  event.stopPropagation();
  toggleChatMenu();
});
deleteChatButton.addEventListener("click", deleteCurrentChat);
document.addEventListener("click", (event) => {
  if (!chatMenuContainer.contains(event.target)) closeChatMenu();
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && !chatMenu.hidden) {
    closeChatMenu();
    chatMenuButton.focus();
  }
});

newChatButton.addEventListener("click", () => {
  historyLoadVersion += 1;
  threadId = createThreadId();
  saveThreadId(threadId);
  saveCheckpointId(null);
  currentHistory = { messages: [] };
  deferredHistoryCheckpoint = null;
  deferredMarkdownRenders.clear();
  showEmptyState();
  setBusy(false);
  input.focus();
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (busy) {
    activeRequestController?.abort();
    return;
  }
  const message = input.value.trim();
  if (!message) return;

  const parentCheckpoint = activeCheckpointId;
  input.value = "";
  resizeInput();
  await submitChatMessage(message, parentCheckpoint);
});

loadHistory();
