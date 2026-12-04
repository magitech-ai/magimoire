// Sandboxed JS workflow worker. Control traffic is NDJSON on stdin/stdout.
'use strict';

const readline = require('node:readline');
const vm = require('node:vm');

const PROTOCOL_VERSION = 5;
const MAX_FRAME_BYTES = 1024 * 1024;

const pending = new Map();
let sequence = 0;
let cancelled = false;

const FATAL = new Set([
  'AGENT_CAP', 'ITEM_CAP', 'CANCELLED', 'SCRIPT_PARSE', 'META_INVALID',
  'INVALID_ARGUMENT', 'UNSUPPORTED_OPTION', 'UNSUPPORTED_SCHEMA',
  'AGENT_START', 'AGENT_RESULT', 'TOOL_RESULT', 'TOOL_START',
  'RESULT_UNSERIALIZABLE', 'RUN_FAILED',
]);

function fatal(code, message) {
  const error = new Error(message || code);
  error.code = code;
  return error;
}

function isFatal(error) {
  return Boolean(error) && typeof error.code === 'string' && FATAL.has(error.code);
}

function errorCode(error) {
  return isFatal(error) ? error.code : 'RUN_FAILED';
}

function send(frame) {
  const wire = JSON.stringify({ ...frame, v: PROTOCOL_VERSION });
  if (Buffer.byteLength(wire) > MAX_FRAME_BYTES) {
    process.stdout.write(JSON.stringify({
      type: 'error', v: PROTOCOL_VERSION,
      code: 'MESSAGE_CAP', message: 'control frame exceeds the byte cap'
    }) + '\n');
    return;
  }
  process.stdout.write(wire + '\n');
}

function progress(kind, value) {
  send({ type: 'progress', kind, value });
}

function deepFreeze(value, seen = new WeakSet()) {
  if (value === null || typeof value !== 'object' || seen.has(value)) return value;
  seen.add(value);
  for (const key of Object.keys(value)) deepFreeze(value[key], seen);
  return Object.freeze(value);
}

function waitFor(callId) {
  return new Promise((resolve, reject) => pending.set(callId, { resolve, reject }));
}

function settle(callId, ok, value, message, code) {
  const waiter = pending.get(callId);
  if (!waiter) return;
  pending.delete(callId);
  if (ok) waiter.resolve(value);
  else waiter.reject(fatal(code || 'AGENT_RESULT', message || 'agent failed'));
}

let maxItemsPerCall = 4096;
function guardItems(items) {
  if (!Array.isArray(items)) throw fatal('ITEM_CAP', 'items must be an array');
  if (items.length > maxItemsPerCall) throw fatal('ITEM_CAP', `too many items (cap ${maxItemsPerCall})`);
}

function makeHooks(rawArgs, toolNames) {
  const args = deepFreeze(JSON.parse(JSON.stringify(rawArgs || {})));
  const agents = [];
  const tools = {};
  if (Array.isArray(toolNames)) {
    for (const name of toolNames) {
      if (typeof name !== 'string' || !name) continue;
      tools[name] = async (...callArgs) => {
        const callId = `tool-${sequence++}`;
        send({ type: 'invoke', callId, name, args: callArgs });
        return await waitFor(callId);
      };
    }
  }

  const parallel = async (thunks) => {
    guardItems(thunks);
    return Promise.all(thunks.map(async (thunk) => {
      try { return await thunk(); }
      catch (error) { if (isFatal(error)) throw error; return null; }
    }));
  };

  const pipeline = async (items, ...stages) => {
    guardItems(items);
    const results = [];
    for (let index = 0; index < items.length; index += 1) {
      let previous = items[index];
      let dropped = false;
      for (const stage of stages) {
        try {
          previous = await stage(previous, items[index], index);
        } catch (error) {
          if (isFatal(error)) throw error;
          dropped = true;
          break;
        }
      }
      results.push(dropped ? null : previous);
    }
    return results;
  };

  return {
    agent: async (prompt, opts = {}) => {
      if (typeof prompt !== 'string' || !prompt) {
        throw fatal('INVALID_ARGUMENT', 'prompt must be a non-empty string');
      }
      const allowed = ['label', 'phase', 'schema', 'provider', 'model'];
      for (const key of Object.keys(opts)) {
        if (!allowed.includes(key)) {
          throw fatal('UNSUPPORTED_OPTION', `unsupported option: ${key}`);
        }
      }
      if (opts.schema !== undefined && typeof opts.schema !== 'object') {
        throw fatal('UNSUPPORTED_SCHEMA', 'schema must be an object');
      }
      if (cancelled) throw fatal('CANCELLED', 'run cancelled');
      if (agents.length >= 1000) throw fatal('AGENT_CAP', 'agent cap exceeded');
      const seq = agents.length + 1;
      const callId = `agent-${sequence++}`;
      agents.push(callId);
      progress('agent-start', {
        callId, seq, prompt,
        label: opts.label || '',
        phase: opts.phase,
        childId: callId,
      });
      try {
        send({ type: 'agent', callId, prompt, opts });
        const value = await waitFor(callId);
        progress('agent-end', { callId, seq, outcome: 'completed' });
        return value;
      } catch (error) {
        progress('agent-end', { callId, seq, outcome: 'failed' });
        throw error;
      }
    },
    parallel,
    pipeline,
    phase: (title) => {
      if (typeof title !== 'string' || !title) {
        throw fatal('INVALID_ARGUMENT', 'phase title must be non-empty');
      }
      progress('phase', title);
    },
    log: (message) => {
      if (typeof message !== 'string' || !message) {
        throw fatal('INVALID_ARGUMENT', 'log message must be non-empty');
      }
      progress('log', message);
    },
    args,
    tools: Object.freeze(tools),
  };
}

async function run(request) {
  maxItemsPerCall = request.maxItemsPerCall || 4096;
  progress('run-start', null);
  try {
    const hooks = makeHooks(request.args, request.tools);
    const context = vm.createContext(Object.freeze(hooks));
    let script;
    try {
      script = new vm.Script(`(async () => {\n${request.script}\n})()`);
    } catch (error) {
      throw fatal('SCRIPT_PARSE', String(error && error.message ? error.message : error));
    }
    const value = await script.runInContext(context, {
      timeout: request.syncTimeoutMs || request.timeoutMs || 5000,
    });
    if (cancelled) throw fatal('CANCELLED', 'run cancelled');
    progress('run-end', 'completed');
    send({ type: 'result', value: value === undefined ? null : value });
  } catch (error) {
    progress('run-end', 'error');
    send({
      type: 'error',
      code: errorCode(error),
      message: String(error && error.message ? error.message : error),
    });
  }
}

const input = readline.createInterface({ input: process.stdin });
input.on('line', (line) => {
  let frame;
  try {
    if (Buffer.byteLength(line) > MAX_FRAME_BYTES) {
      send({ type: 'error', code: 'MESSAGE_CAP', message: 'control frame exceeds the byte cap' });
      return;
    }
    frame = JSON.parse(line);
  } catch { return; }
  if (frame.type !== 'cancel' && frame.v !== PROTOCOL_VERSION) {
    send({ type: 'error', code: 'PROTOCOL_VERSION', message: 'unsupported control frame revision' });
    return;
  }
  if (frame.type === 'run') {
    run(frame);
  } else if (frame.type === 'cancel') {
    cancelled = true;
    for (const id of [...pending.keys()]) {
      settle(id, false, undefined, 'run cancelled', 'CANCELLED');
    }
  } else if (frame.type === 'invokeResult') {
    settle(frame.callId, true, frame.value);
  } else if (frame.type === 'invokeError') {
    settle(frame.callId, false, undefined, frame.message, 'TOOL_RESULT');
  } else if (frame.type === 'agentResult') {
    settle(frame.callId, true, frame.value);
  } else if (frame.type === 'agentError') {
    settle(frame.callId, false, undefined, frame.message, frame.code || 'AGENT_RESULT');
  }
});
input.on('close', () => process.exit(0));
