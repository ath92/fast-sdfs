#!/usr/bin/env node
// Headless-browser smoke test for the web clipmap viewer.
//
// Usage:
//   node scripts/web_smoke.mjs --url http://127.0.0.1:8080/?scene=csg \
//     --fly --out artifacts/web_csg.png [--timeout 180] [--port 9222]
//
// Edit smoke: hold the brush, require multiple stamps, and capture the result:
//   node scripts/web_smoke.mjs --url '.../large_world&pose=hero_eye' \
//     --edit-mode 3 --brush 1.0 --click '640,600' --hold-ms 800 --out artifacts/web_edit.png
//
// The script attaches to an already-running Chrome DevTools endpoint, opens a
// tab, waits for the viewer's `window.__sdfReady` bridge, writes a screenshot,
// and prints the HUD state as JSON. Exit code 1 on timeout, page error, a
// missing render, or an edit-count mismatch.

import { writeFileSync } from 'node:fs';

const args = new Map();
for (let i = 2; i < process.argv.length; i++) {
  const token = process.argv[i];
  if (!token.startsWith('--')) {
    continue;
  }
  const key = token.slice(2);
  const next = process.argv[i + 1];
  if (next === undefined || next.startsWith('--')) {
    args.set(key, 'true');
  } else {
    args.set(key, next);
    i += 1;
  }
}
const url = args.get('url') ?? 'http://127.0.0.1:8080/';
const out = args.get('out') ?? 'artifacts/web_viewer.png';
const port = Number(args.get('port') ?? 9222);
const timeoutSeconds = Number(args.get('timeout') ?? 180);
const width = Number(args.get('width') ?? 1280);
const height = Number(args.get('height') ?? 800);
const edit = args.has('edit') || args.has('edit-mode');
const editMode = Number(args.get('edit-mode') ?? 1);
const clicks = (args.get('click') ?? '')
  .split(';')
  .map((pair) => pair.split(',').map(Number))
  .filter((pair) => pair.length === 2 && pair.every(Number.isFinite));
const brushPresses = Number(args.get('brush-presses') ?? 0);
const holdMs = Number(args.get('hold-ms') ?? 0);
const cameraRoute = args.get('camera-route');
const lookRoute = cameraRoute?.startsWith('look-');
const expectTurnQuality = args.has('expect-turn-quality');
if (cameraRoute && !['sprint-return', 'sprint-turn', 'sprint-stop', 'look-sweep', 'look-ground'].includes(cameraRoute)) {
  throw new Error('unknown --camera-route');
}
if (cameraRoute && (!args.has('perf-out') || clicks.length)) {
  throw new Error('--camera-route needs --perf-out and runs without brush input');
}
if (expectTurnQuality && !lookRoute) {
  throw new Error('--expect-turn-quality needs a mouse-look camera route');
}
const dragTo = args.get('drag-to')?.split(',').map(Number);
if (dragTo && (dragTo.length !== 2 || !dragTo.every(Number.isFinite) || holdMs <= 0)) {
  throw new Error('--drag-to needs x,y and a positive --hold-ms');
}
const timedStroke = Boolean(dragTo || args.has('timed-stroke'));
if (timedStroke && holdMs <= 0) {
  throw new Error('--timed-stroke needs a positive --hold-ms');
}
const expectEdits = args.has('expect-edits')
  ? Number(args.get('expect-edits'))
  : clicks.length > 0
    ? clicks.length * (holdMs > 0 ? 2 : 1)
    : -1;

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

async function connect() {
  const response = await fetch(
    `http://127.0.0.1:${port}/json/new?about:blank`,
    { method: 'PUT' },
  );
  if (!response.ok) {
    throw new Error(`could not open a DevTools target: ${response.status}`);
  }
  const target = await response.json();
  const socket = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => {
    socket.addEventListener('open', resolve, { once: true });
    socket.addEventListener('error', reject, { once: true });
  });

  let nextId = 1;
  const pending = new Map();
  const consoleLines = [];
  const exceptions = [];
  socket.addEventListener('message', (event) => {
    const message = JSON.parse(event.data);
    if (message.id && pending.has(message.id)) {
      const { resolve, reject } = pending.get(message.id);
      pending.delete(message.id);
      if (message.error) {
        reject(new Error(`${message.error.message} (${message.error.code})`));
      } else {
        resolve(message.result);
      }
      return;
    }
    if (message.method === 'Runtime.consoleAPICalled') {
      const text = message.params.args
        .map((arg) => arg.value ?? arg.description ?? '')
        .join(' ');
      consoleLines.push(`${message.params.type}: ${text}`);
    }
    if (message.method === 'Runtime.exceptionThrown') {
      exceptions.push(
        message.params.exceptionDetails.exception?.description ??
          message.params.exceptionDetails.text,
      );
    }
    if (message.method === 'Log.entryAdded') {
      const entry = message.params.entry;
      if (entry.level === 'error') {
        consoleLines.push(`log: ${entry.text}`);
      }
    }
  });

  const send = (method, params = {}) =>
    new Promise((resolve, reject) => {
      const id = nextId++;
      pending.set(id, { resolve, reject });
      socket.send(JSON.stringify({ id, method, params }));
    });

  return { target, socket, send, consoleLines, exceptions };
}

const session = await connect();
const { target, socket, send, consoleLines, exceptions } = session;

await send('Page.enable');
await send('Page.bringToFront');
await send('Runtime.enable');
await send('Log.enable');
await send('Network.enable');
await send('Network.setCacheDisabled', { cacheDisabled: true });
await send('Emulation.setDeviceMetricsOverride', {
  width,
  height,
  deviceScaleFactor: 1,
  mobile: false,
});
const navigation = await send('Page.navigate', { url });
if (navigation.errorText) {
  throw new Error(`could not open the viewer: ${navigation.errorText}`);
}

const probe = `
(() => {
  const text = (id) => {
    const el = document.getElementById(id);
    return el ? el.textContent : null;
  };
  return JSON.stringify({
    ready: window.__sdfReady === true,
    error: window.__sdfError || null,
    scene: window.__sdfScene || null,
    buildMs: window.__sdfBuildMs || 0,
    edits: window.__sdfEdits || 0,
    frames: window.__sdfFrames || 0,
    camera: window.__sdfCamera || null,
    title: text('hud-title'),
    fps: text('hud-fps'),
    stats: text('hud-stats'),
    stream: text('hud-stream'),
    status: text('hud-status'),
    editMode: document.getElementById('edit-mode').value,
    brush: text('brush-value'),
    smoothness: text('smooth-value'),
    uiHidden: document.getElementById('viewer-ui').hidden,
    startVisible: !document.getElementById('start').hidden,
    overlay: document.getElementById('overlay').style.display,
    adapter: text('adapter'),
  });
})()
`;

const deadline = Date.now() + timeoutSeconds * 1000;
let state = null;
while (Date.now() < deadline) {
  const result = await send('Runtime.evaluate', {
    expression: probe,
    returnByValue: true,
  });
  state = JSON.parse(result.result.value);
  if (state.error || state.ready) {
    break;
  }
  await sleep(500);
}

if (!state) {
  console.error('no probe result');
  process.exit(1);
}
if (state.error) {
  console.error(JSON.stringify({ ...state, console: consoleLines, exceptions }, null, 2));
  process.exit(1);
}
if (!state.ready) {
  console.error(
    JSON.stringify(
      { timedOut: true, ...state, console: consoleLines, exceptions },
      null,
      2,
    ),
  );
  process.exit(1);
}

async function waitFor(expression, timeoutMs = 15000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const result = await send('Runtime.evaluate', {
      expression,
      returnByValue: true,
    });
    if (result.result.value === true) {
      return true;
    }
    await sleep(150);
  }
  return false;
}

async function pressKey(code, key) {
  await send('Input.dispatchKeyEvent', { type: 'keyDown', code, key });
  await send('Input.dispatchKeyEvent', { type: 'keyUp', code, key });
}

if (!state.startVisible || !state.uiHidden || state.frames < 1) {
  throw new Error('expected a Start button over a rendered scene with the UI hidden');
}
if (!await waitFor(`window.__sdfFrames > ${state.frames} &&
    !document.getElementById('start').hidden &&
    window.__sdfCamera === ${JSON.stringify(state.camera)} && window.__sdfEdits === 0`)) {
  throw new Error('expected rendering to continue behind Start with the camera and edits paused');
}
const query = new URL(url).searchParams;
if (!query.has('scene') && query.get('stream') !== '0' && !query.has('autopilot')) {
  if (state.scene !== 'fbm_world_500m' || !state.status.includes(' · walking · ') ||
      state.editMode !== '4' || state.brush !== '0.50 m' || state.smoothness !== '80%') {
    throw new Error(`unexpected default viewer settings: ${JSON.stringify(state)}`);
  }
}

// Model the browser's pointer-lock event in headless Chrome. Dispatch it only
// when the Start button actually calls requestPointerLock on the canvas.
await send('Runtime.evaluate', {
  expression: `(() => {
    const canvas = document.getElementById('view');
    canvas.requestPointerLock = () => {
      Object.defineProperty(document, 'pointerLockElement', { configurable: true, value: canvas });
      document.dispatchEvent(new Event('pointerlockchange'));
    };
    document.getElementById('start').click();
    delete canvas.requestPointerLock;
  })()`,
});
if (!await waitFor(`window.__sdfPointerLocked === true &&
    getComputedStyle(document.getElementById('overlay')).display === 'none'`)) {
  throw new Error('clicking Start did not activate the viewer');
}
await send('Runtime.evaluate', {
  expression: `delete document.pointerLockElement;
    document.dispatchEvent(new Event('pointerlockchange'));`,
});
if (!await waitFor('window.__sdfPointerLocked === false')) {
  throw new Error('the viewer did not register pointer release');
}
await pressKey('KeyH', 'h');
if (!await waitFor("!document.getElementById('viewer-ui').hidden")) {
  throw new Error('H did not show the viewer UI');
}
await pressKey('KeyH', 'h');
if (!await waitFor("document.getElementById('viewer-ui').hidden")) {
  throw new Error('H did not hide the viewer UI');
}
if ((args.has('fly') || (cameraRoute && !lookRoute)) && state.status.includes(' · walking · ')) {
  await pressKey('KeyC', 'c');
  if (!await waitFor("document.getElementById('hud-status').textContent.includes(' · flight · ')")) {
    throw new Error('C did not switch the viewer to flight');
  }
}
if (args.has('reset-camera') || cameraRoute) {
  await pressKey('KeyR', 'r');
}

// Let the first render compile its pipelines before scripting input; otherwise
// a long first frame can swallow the toggle and the clicks.
await sleep(1200);
let cameraRouteTimes;
if (cameraRoute) {
  const { result, exceptionDetails } = await send('Runtime.evaluate', {
    expression: `(async route => {
      const pause = ms => new Promise(resolve => setTimeout(resolve, ms));
      const key = (type, code) => window.dispatchEvent(new KeyboardEvent(type, {code}));
      const canvas = document.getElementById('view');
      if (route.startsWith('look-')) {
        Object.defineProperty(document, 'pointerLockElement', {configurable: true, value: canvas});
        document.dispatchEvent(new Event('pointerlockchange'));
        const move = (movementX, movementY = 0) =>
          document.dispatchEvent(new MouseEvent('mousemove', {movementX, movementY}));
        if (route === 'look-ground') {
          move(0, 120);
          await pause(250);
        }
        window.__sdfPerf.clear();
        const start = performance.now();
        const duration = 2400;
        const pixelsPerMillisecond = (2 * Math.PI) / (0.0032 * duration);
        let sent = 0;
        while (sent < Math.round(duration * pixelsPerMillisecond)) {
          await pause(8);
          const next = Math.round(Math.min(duration, performance.now() - start) * pixelsPerMillisecond);
          move(next - sent);
          sent = next;
        }
        // Let the frame loop consume the last accumulated mouse delta.
        await pause(75);
        const stop = performance.now();
        delete document.pointerLockElement;
        document.dispatchEvent(new Event('pointerlockchange'));
        return {start, stop, duration, sent};
      }
      window.__sdfPerf.clear();
      const start = performance.now();
      key('keydown', 'ShiftLeft');
      key('keydown', 'KeyW');
      await pause(1600);
      const change = performance.now();
      key('keyup', 'KeyW');
      if (route === 'sprint-turn') {
        Object.defineProperty(document, 'pointerLockElement', {configurable: true, value: canvas});
        document.dispatchEvent(new Event('pointerlockchange'));
        // Match OrbitCamera::look's 0.0032 radians per CSS pixel.
        document.dispatchEvent(new MouseEvent('mousemove', {movementX: Math.round(Math.PI / 0.0032)}));
        key('keydown', 'KeyW');
      } else if (route === 'sprint-return') {
        key('keydown', 'KeyS');
      }
      if (route !== 'sprint-stop') await pause(1600);
      const stop = performance.now();
      key('keyup', 'KeyW');
      key('keyup', 'KeyS');
      key('keyup', 'ShiftLeft');
      if (route === 'sprint-turn') {
        delete document.pointerLockElement;
        document.dispatchEvent(new Event('pointerlockchange'));
      }
      return {start, change, stop};
    })(${JSON.stringify(cameraRoute)})`,
    awaitPromise: true,
    returnByValue: true,
  });
  if (exceptionDetails || !result.value) {
    throw new Error('camera route did not complete; enable perf=1');
  }
  cameraRouteTimes = result.value;
}
if (edit) {
  await send('Runtime.evaluate', {
    expression: `(() => {
      const select = document.getElementById('edit-mode');
      select.value = '${editMode}';
      select.dispatchEvent(new Event('change', { bubbles: true }));
      return select.value;
    })()`,
    returnByValue: true,
  });
  await waitFor(`window.__sdfEditMode === ${editMode}`);
}
if (args.has('brush')) {
  const radius = Number(args.get('brush'));
  await send('Runtime.evaluate', {
    expression: `(() => {
      const range = document.getElementById('brush');
      range.value = '${radius}';
      range.dispatchEvent(new Event('input', { bubbles: true }));
    })()`,
  });
  await waitFor(`document.getElementById('brush-value').textContent === '${radius.toFixed(2)} m'`);
}
if (args.has('smoothness')) {
  const percent = Number(args.get('smoothness'));
  await send('Runtime.evaluate', {
    expression: `(() => {
      const range = document.getElementById('smoothness');
      range.value = '${percent}';
      range.dispatchEvent(new Event('input', { bubbles: true }));
    })()`,
  });
  await waitFor(`document.getElementById('smooth-value').textContent === '${percent}%'`);
}
for (let i = 0; i < brushPresses; i++) {
  await send('Input.dispatchKeyEvent', {
    type: 'keyDown',
    code: 'BracketRight',
    key: ']',
    windowsVirtualKeyCode: 221,
    nativeVirtualKeyCode: 221,
  });
  await send('Input.dispatchKeyEvent', {
    type: 'keyUp',
    code: 'BracketRight',
    key: ']',
    windowsVirtualKeyCode: 221,
    nativeVirtualKeyCode: 221,
  });
  await sleep(180);
}
if (brushPresses > 0) {
  await waitFor("document.getElementById('hud-status').textContent.includes('brush radius')");
}
const strokeDurationsMs = [];
for (const [x, y] of clicks) {
  if (timedStroke) {
    // Time the gesture in the page so a DevTools round trip for each pointer
    // move cannot extend the stroke when the renderer is busy.
    const { result, exceptionDetails } = await send('Runtime.evaluate', {
      expression: `((x, y, endX, endY, durationMs) => new Promise(resolve => {
        const canvas = document.getElementById('view');
        const pointer = (kind, clientX, clientY, buttons) =>
          canvas.dispatchEvent(new PointerEvent(kind, {
            pointerId: 0x5df, pointerType: 'mouse', isPrimary: true, button: 0,
            clientX, clientY, buttons, bubbles: true, cancelable: true,
          }));
        const started = performance.now();
        pointer('pointerdown', x, y, 1);
        const step = () => {
          const elapsed = performance.now() - started;
          if (elapsed >= durationMs) {
            pointer('pointerup', endX, endY, 0);
            resolve(elapsed);
          } else {
            const progress = elapsed / durationMs;
            pointer('pointermove', x + (endX - x) * progress, y + (endY - y) * progress, 1);
            setTimeout(step, Math.min(16, durationMs - elapsed));
          }
        };
        window.setTimeout(step, 0);
      }))(...${JSON.stringify([x, y, ...(dragTo ?? [x, y]), holdMs])})`,
      awaitPromise: true,
      returnByValue: true,
    });
    if (exceptionDetails || !Number.isFinite(result.value)) {
      throw new Error('timed stroke did not complete');
    }
    strokeDurationsMs.push(result.value);
  } else {
    await send('Input.dispatchMouseEvent', {
      type: 'mousePressed', x, y, button: 'left', buttons: 1, clickCount: 1,
    });
    if (holdMs > 0) {
      await sleep(holdMs);
    }
    await send('Input.dispatchMouseEvent', {
      type: 'mouseReleased', x, y, button: 'left', buttons: 0, clickCount: 1,
    });
  }
  await sleep(600);
}
let edits = 0;
if (expectEdits >= 0) {
  for (let i = 0; i < 40 && edits < expectEdits; i++) {
    const result = await send('Runtime.evaluate', {
      expression: 'window.__sdfEdits || 0',
      returnByValue: true,
    });
    edits = Number(result.result.value ?? 0);
    if (edits >= expectEdits) break;
    await sleep(250);
  }
  if (edits < expectEdits) {
    console.error(
      JSON.stringify({ editMismatch: true, expected: expectEdits, actual: edits }, null, 2),
    );
    process.exit(1);
  }
}

if (args.has('perf-out') && expectEdits > 0) {
  const settled = await waitFor(`window.__sdfEdits >= ${expectEdits} &&
    window.__sdfPerf?.snapshot()
      .filter(sample => sample.kind === 'stamp-to-submit').length === window.__sdfEdits`);
  if (!settled) {
    throw new Error('timed out waiting for the authored stamps to reach canvas submission');
  }
  const { result } = await send('Runtime.evaluate', {
    expression: 'window.__sdfEdits',
    returnByValue: true,
  });
  edits = result.value;
}

// Let a few rendered frames settle before the capture.
await sleep(1500);
if (holdMs > 0 && clicks.length > 0 && expectEdits >= 0) {
  const result = await send('Runtime.evaluate', {
    expression: 'window.__sdfEdits || 0',
    returnByValue: true,
  });
  if (result.result.value !== edits) {
    throw new Error('the brush continued stamping after release');
  }
}

const shot = await send('Page.captureScreenshot', {
  format: 'png',
  captureBeyondViewport: false,
});
writeFileSync(out, Buffer.from(shot.data, 'base64'));

const canvasOut = args.get('canvas-out');
if (canvasOut) {
  const dataUrl = await send('Runtime.evaluate', {
    expression: "document.getElementById('view').toDataURL('image/png')",
    returnByValue: true,
  });
  const value = dataUrl.result.value ?? '';
  const comma = value.indexOf(',');
  if (comma > 0) {
    writeFileSync(canvasOut, Buffer.from(value.slice(comma + 1), 'base64'));
  } else {
    console.error('canvas toDataURL unavailable:', value.slice(0, 200));
  }
}

const final = await send('Runtime.evaluate', {
  expression: probe,
  returnByValue: true,
});
const summary = JSON.parse(final.result.value);
const perfOut = args.get('perf-out');
if (perfOut) {
  const { result } = await send('Runtime.evaluate', {
    expression: 'window.__sdfPerf?.snapshot()',
    returnByValue: true,
  });
  const samples = result.value;
  if (!Array.isArray(samples) || !samples.some((sample) => sample.kind === 'present-submit')) {
    throw new Error('no performance samples captured; add perf=1 to the viewer URL');
  }
  if (lookRoute && !samples.some((sample) => sample.kind === 'look')) {
    throw new Error('no mouse-look input reached a frame');
  }
  if (expectTurnQuality) {
    const { start, duration } = cameraRouteTimes;
    const renders = samples.filter((sample) => sample.kind === 'render-submit');
    const settled = renders.at(-1)?.traceHeight;
    if (!(settled > 540) || !renders.some((sample) =>
      sample.start >= start && sample.start < start + duration && sample.traceHeight === 540)) {
      throw new Error('expected fast mouse-look frames at 540p and full quality after turning');
    }
  }
  if (cameraRoute && !lookRoute && !samples.some((sample) => sample.kind === 'camera-coverage')) {
    throw new Error('no camera probes captured; add perf_camera_probe=1 to the viewer URL');
  }
  writeFileSync(perfOut, JSON.stringify(samples, null, 2));
  if (clicks.length > 0 && expectEdits > 0) {
    const queued = samples.filter((sample) => sample.kind === 'edit-enqueue' && sample.accepted);
    const publishedStamps = samples.filter((sample) => sample.kind === 'stamp-to-submit');
    if (publishedStamps.length < expectEdits || !queued.every((edit) =>
      samples.some((sample) => sample.kind === 'present-submit' &&
        sample.revision === edit.revision && sample.start >= edit.end))) {
      throw new Error(`expected accepted edits to reach a canvas submission; see ${perfOut}`);
    }
  }
}
let undoVerified = false;
if (args.has('undo-last')) {
  if (!perfOut || summary.edits < 1) {
    throw new Error('--undo-last needs --perf-out and at least one authored edit');
  }
  await pressKey('KeyZ', 'z');
  undoVerified = await waitFor(`window.__sdfEdits === ${summary.edits - 1} &&
    window.__sdfPerf.snapshot().some(sample =>
      sample.kind === 'undo-enqueue' && sample.accepted &&
      window.__sdfPerf.snapshot().some(frame => frame.kind === 'present-submit' &&
        frame.revision === sample.revision && frame.start >= sample.end))`);
  if (!undoVerified) {
    throw new Error('undo did not remove exactly one stamp and reach canvas submission');
  }
}
console.log(
  JSON.stringify(
    {
      ok: true,
      out,
      console: consoleLines,
      exceptions,
      ...(strokeDurationsMs.length ? { strokeDurationsMs } : {}),
      ...(cameraRouteTimes ? { cameraRouteTimes } : {}),
      ...(undoVerified ? { undoVerified } : {}),
      ...summary,
    },
    null,
    2,
  ),
);

await send('Page.close');
socket.close();
process.exit(0);
