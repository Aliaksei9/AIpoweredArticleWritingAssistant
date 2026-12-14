export class BackgroundJob {
  constructor(api, endpoint, wait = () => new Promise(resolve => setTimeout(resolve, 1000)), requestTimeoutMs = 15_000) {
    this.api = api;
    this.endpoint = endpoint;
    this.wait = wait;
    this.active = null;
    this.requestTimeoutMs = requestTimeoutMs;
  }

  async request(path, options) {
    const controller = new AbortController();
    let timer;
    const deadline = new Promise((_, reject) => {
      timer = setTimeout(() => {
        reject(new Error("Сервер не ответил вовремя. Повторите проверку."));
        controller.abort();
      }, this.requestTimeoutMs);
    });
    try {
      return await Promise.race([this.api(path, { ...options, signal: controller.signal }), deadline]);
    } finally {
      clearTimeout(timer);
    }
  }

  async stop(request) {
    if (!request || request.finished) return;
    try {
      const job = await request.creation;
      if (job && !request.finished) await this.request(`${this.endpoint}/${job.id}`, { method: "DELETE" });
    } catch { /* A failed or already expired job needs no further action. */ }
  }

  cancel() {
    const request = this.active;
    this.active = null;
    return this.stop(request);
  }

  async start(body, { current, update, done, fail }) {
    void this.cancel();
    const request = { finished: false, creation: this.request(this.endpoint, { method: "POST", body }) };
    this.active = request;
    const valid = () => this.active === request && current();
    try {
      const job = await request.creation;
      while (job && valid()) {
        await this.wait();
        if (!valid()) return;
        const state = await this.request(`${this.endpoint}/${job.id}`);
        if (!valid()) return;
        update?.(state);
        if (["succeeded", "failed", "cancelled"].includes(state.status)) {
          request.finished = true;
          done(state);
          return;
        }
      }
    } catch (error) {
      if (valid()) fail(error);
    } finally {
      if (this.active === request) void this.cancel();
    }
  }
}
