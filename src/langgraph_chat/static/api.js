const API_BASE = "/api/v1";

async function errorFromResponse(response, fallback) {
  let message = fallback;
  try {
    const data = await response.json();
    message = data.detail || fallback;
  } catch (_) {
    // Keep the endpoint-specific fallback for non-JSON server responses.
  }
  const error = new Error(message);
  error.status = response.status;
  return error;
}

async function postStream(path, body, signal) {
  const response = await fetch(`${API_BASE}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
  if (!response.ok) throw await errorFromResponse(response, "The agent could not respond.");
  return response;
}

export async function loadConversation(threadId, checkpointId = null) {
  const query = checkpointId ? `?checkpoint=${encodeURIComponent(checkpointId)}` : "";
  const response = await fetch(
    `${API_BASE}/history/${encodeURIComponent(threadId)}${query}`,
  );
  if (!response.ok) throw await errorFromResponse(response, "Could not load conversation history.");
  return response.json();
}

export async function listThreads() {
  const response = await fetch(`${API_BASE}/threads`);
  if (!response.ok) throw await errorFromResponse(response, "Could not load conversation history.");
  const data = await response.json();
  return data.threads;
}

export function sendMessage(threadId, checkpointId, message, signal) {
  return postStream("/chat", {
    message,
    thread_id: threadId,
    parent_checkpoint_id: checkpointId,
  }, signal);
}

export function editMessageBranch(threadId, checkpointId, content, signal) {
  return postStream("/messages/edit", {
    thread_id: threadId,
    checkpoint_id: checkpointId,
    content,
  }, signal);
}

export function regenerateMessageBranch(threadId, checkpointId, signal) {
  return postStream("/messages/regenerate", {
    thread_id: threadId,
    checkpoint_id: checkpointId,
  }, signal);
}

export async function deleteThread(threadId) {
  const response = await fetch(`${API_BASE}/threads/${encodeURIComponent(threadId)}`, {
    method: "DELETE",
  });
  if (!response.ok) throw await errorFromResponse(response, "Could not delete conversation.");
}

export async function consumeEventStream(response, onToken = () => {}) {
  if (!response.body) throw new Error("Streaming is not supported by this browser.");

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let completedCheckpoint = null;

  function processLine(line) {
    if (!line.trim()) return;
    const streamEvent = JSON.parse(line);
    if (streamEvent.version !== 1) throw new Error("Unsupported stream version.");
    if (streamEvent.type === "token") onToken(streamEvent.content);
    else if (streamEvent.type === "done") completedCheckpoint = streamEvent.checkpoint_id;
    else if (streamEvent.type === "error") throw new Error(streamEvent.message);
  }

  while (true) {
    const { value, done } = await reader.read();
    buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
    const lines = buffer.split("\n");
    buffer = lines.pop() || "";
    lines.forEach(processLine);
    if (done) break;
  }
  processLine(buffer);
  if (!completedCheckpoint) throw new Error("The response ended before it was saved.");
  return completedCheckpoint;
}
