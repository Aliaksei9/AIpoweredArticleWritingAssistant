import assert from "node:assert/strict";
import test from "node:test";
import { BackgroundJob } from "../src/ui/static/background_job.mjs";

test("polling forwards progress and the terminal result exactly once", async () => {
  const replies = [{ id: "a" }, { status: "running" }, { status: "succeeded" }], methods = [], seen = [];
  const jobs = new BackgroundJob(async (_, options) => {
    methods.push(options?.method || "GET");
    return replies.shift();
  }, "/jobs", async () => {});
  await jobs.start({}, { current: () => true, update: state => seen.push(state.status),
    done: state => seen.push(`done:${state.status}`), fail: assert.fail });
  await jobs.cancel();
  assert.deepEqual(methods, ["POST", "GET", "GET"]);
  assert.deepEqual(seen, ["running", "succeeded", "done:succeeded"]);
});

test("cancelling while creation is pending deletes it once and suppresses its result", async () => {
  let created, started;
  const pending = new Promise(resolve => { created = resolve; });
  const posting = new Promise(resolve => { started = resolve; });
  const methods = [];
  const jobs = new BackgroundJob(async (_, options) => {
    methods.push(options?.method || "GET");
    if (options?.method === "POST") { started(); return pending; }
  }, "/jobs", async () => {});
  const running = jobs.start({}, { current: () => true, done: assert.fail, fail: assert.fail });
  await posting;
  const cancelled = jobs.cancel();
  created({ id: "a" });
  await Promise.all([cancelled, running]);
  assert.deepEqual(methods, ["POST", "DELETE"]);
});

test("a new job can run while the cancelled POST is still outstanding", async () => {
  let release, posts = 0, completed = 0;
  const pending = new Promise(resolve => { release = resolve; });
  const jobs = new BackgroundJob(async (_, options) => {
    if (options?.method === "POST") return ++posts === 1 ? pending : { id: "next" };
    return { status: "succeeded" };
  }, "/jobs", async () => {});
  const first = jobs.start({}, { current: () => true, done: assert.fail, fail: assert.fail });
  const cancelled = jobs.cancel();
  await jobs.start({}, { current: () => true, done: () => completed++, fail: assert.fail });
  assert.equal(completed, 1);
  release({ id: "first" });
  await Promise.all([first, cancelled]);
});

test("outstanding requests time out and abort their HTTP fetch", async () => {
  let signal, error;
  const jobs = new BackgroundJob((_, options) => {
    signal = options.signal;
    return new Promise(() => {});
  }, "/jobs", async () => {}, 5);
  await jobs.start({}, { current: () => true, done: assert.fail, fail: value => { error = value; } });
  assert.match(error.message, /не ответил вовремя/);
  assert.equal(signal.aborted, true);
});
