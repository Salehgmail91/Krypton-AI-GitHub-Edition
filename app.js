
"use strict";

/*
 * Krypton AI 0.2.0
 * GPT-style Transformer inference engine.
 * UTF-8 byte-level tokenizer.
 * No pretrained model and no external AI API.
 */

const CONFIG = {
  modelPath: "./model.json",
  maxInputLength: 160,
  maxOutputLength: 240,
  temperature: 0.8,
  topK: 30,
  repetitionPenalty: 1.15
};

const elements = {
  form: document.getElementById("chatForm"),
  prompt: document.getElementById("prompt"),
  send: document.getElementById("sendButton"),
  messages: document.getElementById("messages"),
  welcome: document.getElementById("welcome"),
  conversation: document.getElementById("conversation"),
  status: document.getElementById("status"),
  newChat: document.getElementById("newChat"),
  history: document.getElementById("history")
};

const encoder = new TextEncoder();
const decoder = new TextDecoder();

let model = null;
let busy = false;
let conversationCount = 0;

function setStatus(message, ready = false) {
  elements.status.textContent = "● " + message;
  elements.status.style.color = ready ? "#a7e8c1" : "#91a0b8";
}

function addMessage(role, content) {
  elements.welcome.style.display = "none";

  const message = document.createElement("div");
  message.className = "message " + role;

  const avatar = document.createElement("div");
  avatar.className = "avatar";
  avatar.textContent = role === "user" ? "شما" : "K";

  const text = document.createElement("div");
  text.className = "message-content";
  text.textContent = content;

  message.append(avatar, text);
  elements.messages.appendChild(message);

  elements.conversation.scrollTop =
    elements.conversation.scrollHeight;

  return text;
}

function validateModel(data) {
  if (
    !data ||
    data.format !== "krypton-transformer-v2" ||
    data.vocab_size !== 256 ||
    !data.weights
  ) {
    throw new Error("قالب مدل معتبر نیست.");
  }

  if (
    data.block_size !== 128 ||
    data.d_model !== 64 ||
    data.heads !== 4 ||
    data.layers !== 2
  ) {
    throw new Error("ابعاد مدل با موتور اجرا سازگار نیست.");
  }

  for (const [name, values] of Object.entries(data.weights)) {
    if (
      !Array.isArray(values) ||
      !values.every(Number.isFinite)
    ) {
      throw new Error("وزن نامعتبر: " + name);
    }
  }

  function get(name, expected) {
    const values = data.weights[name];

    if (!values || values.length !== expected) {
      throw new Error("اندازه وزن اشتباه است: " + name);
    }

    return Float32Array.from(values);
  }

  const D = data.d_model;
  const H = D / data.heads;
  const weights = {};

  weights.tokenEmbedding =
    get("token_embedding.weight", 256 * D);

  weights.positionEmbedding =
    get("position_embedding.weight", data.block_size * D);

  for (let layer = 0; layer < data.layers; layer++) {
    const prefix = "blocks." + layer + ".";

    for (let head = 0; head < data.heads; head++) {
      const p = prefix + "attention.heads." + head + ".";

      for (const name of ["key", "query", "value"]) {
        weights[p + name] = get(p + name + ".weight", H * D);
      }
    }

    weights[prefix + "attention.projection.weight"] =
      get(prefix + "attention.projection.weight", D * D);

    weights[prefix + "attention.projection.bias"] =
      get(prefix + "attention.projection.bias", D);

    weights[prefix + "feed_forward.network.0.weight"] =
      get(prefix + "feed_forward.network.0.weight", D * 4 * D);

    weights[prefix + "feed_forward.network.0.bias"] =
      get(prefix + "feed_forward.network.0.bias", D * 4);

    weights[prefix + "feed_forward.network.2.weight"] =
      get(prefix + "feed_forward.network.2.weight", D * D * 4);

    weights[prefix + "feed_forward.network.2.bias"] =
      get(prefix + "feed_forward.network.2.bias", D);

    for (const norm of ["norm1", "norm2"]) {
      weights[prefix + norm + ".weight"] =
        get(prefix + norm + ".weight", D);

      weights[prefix + norm + ".bias"] =
        get(prefix + norm + ".bias", D);
    }
  }

  weights.finalNormWeight = get("final_norm.weight", D);
  weights.finalNormBias = get("final_norm.bias", D);
  weights.outputWeight = get("output.weight", 256 * D);
  weights.outputBias = get("output.bias", 256);

  return {
    ...data,
    weights
  };
}

async function loadModel() {
  setStatus("در حال بارگذاری مدل...");

  try {
    const response = await fetch(
      CONFIG.modelPath + "?v=" + Date.now()
    );

    if (!response.ok) {
      throw new Error("فایل مدل پیدا نشد.");
    }

    model = validateModel(await response.json());

    setStatus("مدل Transformer آماده است", true);
    return true;

  } catch (error) {
    model = null;
    setStatus("مدل هنوز آماده نیست");
    console.error("Krypton AI:", error);
    return false;
  }
}

function linear(input, weight, bias, outputSize, inputSize) {
  const output = new Float32Array(outputSize);

  for (let o = 0; o < outputSize; o++) {
    let sum = bias ? bias[o] : 0;
    const offset = o * inputSize;

    for (let i = 0; i < inputSize; i++) {
      sum += input[i] * weight[offset + i];
    }

    output[o] = sum;
  }

  return output;
}

function layerNorm(input, weight, bias) {
  const size = input.length;
  let mean = 0;

  for (let i = 0; i < size; i++) {
    mean += input[i];
  }

  mean /= size;

  let variance = 0;

  for (let i = 0; i < size; i++) {
    const difference = input[i] - mean;
    variance += difference * difference;
  }

  variance /= size;

  const output = new Float32Array(size);
  const inverse = 1 / Math.sqrt(variance + 1e-5);

  for (let i = 0; i < size; i++) {
    output[i] =
      (input[i] - mean) * inverse * weight[i] + bias[i];
  }

  return output;
}

function addVectors(a, b) {
  const result = new Float32Array(a.length);

  for (let i = 0; i < a.length; i++) {
    result[i] = a[i] + b[i];
  }

  return result;
}

function softmax(values) {
  let maximum = -Infinity;

  for (const value of values) {
    if (value > maximum) maximum = value;
  }

  const result = new Float32Array(values.length);
  let total = 0;

  for (let i = 0; i < values.length; i++) {
    result[i] = Math.exp(values[i] - maximum);
    total += result[i];
  }

  if (!Number.isFinite(total) || total === 0) {
    return result.fill(1 / result.length);
  }

  for (let i = 0; i < result.length; i++) {
    result[i] /= total;
  }

  return result;
}

function forwardAttention(input, prefix) {
  const D = model.d_model;
  const heads = model.heads;
  const headSize = D / heads;
  const length = input.length;

  const output = Array.from(
    { length },
    () => new Float32Array(D)
  );

  for (let h = 0; h < heads; h++) {
    const p = prefix + "attention.heads." + h + ".";

    const keys = input.map(x =>
      linear(x, model.weights[p + "key"], null, headSize, D)
    );

    const queries = input.map(x =>
      linear(x, model.weights[p + "query"], null, headSize, D)
    );

    const values = input.map(x =>
      linear(x, model.weights[p + "value"], null, headSize, D)
    );

    for (let t = 0; t < length; t++) {
      const scores = new Float32Array(t + 1);

      for (let s = 0; s <= t; s++) {
        let score = 0;

        for (let j = 0; j < headSize; j++) {
          score += queries[t][j] * keys[s][j];
        }

        scores[s] = score / Math.sqrt(headSize);
      }

      const probabilities = softmax(scores);

      for (let j = 0; j < headSize; j++) {
        let value = 0;

        for (let s = 0; s <= t; s++) {
          value += probabilities[s] * values[s][j];
        }

        output[t][h * headSize + j] = value;
      }
    }
  }

  return output.map(x =>
    linear(
      x,
      model.weights[prefix + "attention.projection.weight"],
      model.weights[prefix + "attention.projection.bias"],
      D,
      D
    )
  );
}

function forwardFeedForward(input, prefix) {
  const w = model.weights;

  let hidden = linear(
    input,
    w[prefix + "feed_forward.network.0.weight"],
    w[prefix + "feed_forward.network.0.bias"],
    model.d_model * 4,
    model.d_model
  );

  for (let i = 0; i < hidden.length; i++) {
    const x = hidden[i];
    hidden[i] = 0.5 * x * (1 + Math.tanh(
      0.7978845608 * (x + 0.044715 * x * x * x)
    ));
  }

  return linear(
    hidden,
    w[prefix + "feed_forward.network.2.weight"],
    w[prefix + "feed_forward.network.2.bias"],
    model.d_model,
    model.d_model * 4
  );
}

function forward(tokens) {
  const D = model.d_model;
  const w = model.weights;
  const length = tokens.length;

  let sequence = tokens.map((token, position) => {
    const result = new Float32Array(D);

    for (let j = 0; j < D; j++) {
      result[j] =
        w.tokenEmbedding[token * D + j] +
        w.positionEmbedding[position * D + j];
    }

    return result;
  });

  for (let layer = 0; layer < model.layers; layer++) {
    const prefix = "blocks." + layer + ".";

    const normalized1 = sequence.map(x =>
      layerNorm(
        x,
        w[prefix + "norm1.weight"],
        w[prefix + "norm1.bias"]
      )
    );

    const attention = forwardAttention(normalized1, prefix);

    sequence = sequence.map((x, i) =>
      addVectors(x, attention[i])
    );

    const normalized2 = sequence.map(x =>
      layerNorm(
        x,
        w[prefix + "norm2.weight"],
        w[prefix + "norm2.bias"]
      )
    );

    const feedForward = normalized2.map(x =>
      forwardFeedForward(x, prefix)
    );

    sequence = sequence.map((x, i) =>
      addVectors(x, feedForward[i])
    );
  }

  const finalState = layerNorm(
    sequence[length - 1],
    w.finalNormWeight,
    w.finalNormBias
  );

  return linear(
    finalState,
    w.outputWeight,
    w.outputBias,
    256,
    D
  );
}

function sampleToken(logits, recentTokens) {
  const candidates = [];

  for (let i = 0; i < logits.length; i++) {
    let value = logits[i];

    if (recentTokens.includes(i)) {
      value -= Math.log(CONFIG.repetitionPenalty);
    }

    candidates.push({ index: i, value: value / CONFIG.temperature });
  }

  candidates.sort((a, b) => b.value - a.value);

  const selected = candidates.slice(
    0,
    Math.min(CONFIG.topK, candidates.length)
  );

  const probabilities = softmax(
    selected.map(x => x.value)
  );

  let random = Math.random();

  for (let i = 0; i < selected.length; i++) {
    random -= probabilities[i];

    if (random <= 0) {
      return selected[i].index;
    }
  }

  return selected[0].index;
}

function generateText(input) {
  if (!model) {
    throw new Error("مدل بارگذاری نشده است.");
  }

  let tokens = Array.from(
    encoder.encode(input.slice(-CONFIG.maxInputLength))
  );

  if (tokens.length === 0) {
    tokens = [32];
  }

  let generated = [];

  for (let step = 0; step < CONFIG.maxOutputLength; step++) {
    const context = tokens.slice(-model.block_size);
    const logits = forward(context);

    const recent = generated.slice(-32);
    const next = sampleToken(logits, recent);

    generated.push(next);
    tokens.push(next);
  }

  return decoder.decode(
    new Uint8Array(generated)
  ).trim();
}

async function handleMessage(event) {
  event.preventDefault();

  if (busy) return;

  const input = elements.prompt.value.trim();
  if (!input) return;

  if (!model) {
    addMessage("user", input);
    addMessage(
      "assistant",
      "مدل Krypton AI هنوز آماده نیست. ابتدا باید آموزش مدل کامل شود."
    );
    elements.prompt.value = "";
    return;
  }

  busy = true;
  elements.send.disabled = true;

  addMessage("user", input);
  elements.prompt.value = "";

  const responseElement = addMessage(
    "assistant",
    "در حال تولید پاسخ..."
  );

  try {
    const response = generateText(input);

    responseElement.textContent =
      response || "مدل خروجی قابل نمایش تولید نکرد.";

  } catch (error) {
    responseElement.textContent =
      "خطا در اجرای مدل: " + error.message;

    console.error(error);
  }

  busy = false;
  elements.send.disabled = false;
  elements.prompt.focus();
}

function createNewChat() {
  elements.messages.replaceChildren();
  elements.welcome.style.display = "block";

  conversationCount++;

  elements.history.textContent =
    "گفت‌وگوی جدید " + conversationCount;

  elements.prompt.value = "";
  elements.prompt.focus();
}

elements.form.addEventListener("submit", handleMessage);
elements.newChat.addEventListener("click", createNewChat);

elements.prompt.addEventListener("input", () => {
  elements.prompt.style.height = "auto";
  elements.prompt.style.height =
    Math.min(elements.prompt.scrollHeight, 150) + "px";
});

elements.prompt.addEventListener("keydown", event => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    elements.form.requestSubmit();
  }
});

loadModel();
