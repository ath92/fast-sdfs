import init, { BrowserPlanner } from './pkg/sdf_web.js';

let planner;
let memory;
self.onmessage = async ({ data }) => {
  try {
    if (typeof data === 'string') {
      memory = (await init()).memory;
      planner = new BrowserPlanner(data);
      self.postMessage('ready');
      return;
    }
    const started = performance.now();
    const result = planner.plan(data);
    self.postMessage(
      [performance.now() - started, result, memory.buffer.byteLength],
      [result.buffer],
    );
  } catch (error) {
    self.postMessage(String(error));
  }
};
