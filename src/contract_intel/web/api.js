// Thin wrapper over the REST API. Every call returns parsed JSON or throws ApiError.

export class ApiError extends Error {
  constructor(status, detail) {
    super(typeof detail === "string" ? detail : (detail && detail.message) || `Request failed (${status})`);
    this.status = status;
    this.detail = detail;
  }
}

async function request(path, options = {}) {
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new ApiError(0, "Cannot reach the server. Is it running?");
  }
  if (response.status === 204) return null;
  let body = null;
  try { body = await response.json(); } catch { /* not JSON */ }
  if (!response.ok) {
    let detail = body && body.detail;
    if (Array.isArray(detail)) detail = detail.map((d) => d.msg).join("; ");
    throw new ApiError(response.status, detail || `Request failed (${response.status})`);
  }
  return body;
}

const json = (method, body) => ({
  method,
  headers: { "content-type": "application/json" },
  body: body === undefined ? undefined : JSON.stringify(body),
});

export const api = {
  config: () => request("/config"),
  listDocuments: () => request("/documents?limit=100"),
  getDocument: (id) => request(`/documents/${id}`),
  upload: (file) => {
    const form = new FormData();
    form.append("file", file);
    return request("/documents", { method: "POST", body: form });
  },
  remove: (id) => request(`/documents/${id}`, { method: "DELETE" }),
  fileUrl: (id) => `/documents/${id}/file`,
  startExtraction: (id) => request(`/documents/${id}/extract`, json("POST")),
  getExtraction: (id) => request(`/documents/${id}/extraction`),
  startRisks: (id) => request(`/documents/${id}/risks`, json("POST")),
  getRisks: (id) => request(`/documents/${id}/risks`),
  ask: (id, question) => request(`/documents/${id}/ask`, json("POST", { question })),
};
