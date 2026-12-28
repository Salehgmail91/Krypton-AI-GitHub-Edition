
"use strict";

/*
 * Krypton AI - Neural Engine 0.1
 * Architecture: Character-level Vanilla RNN
 * No pretrained weights or external AI APIs.
 */

const CONFIG = {
  modelPath: "./model.json",
  maxInputLength: 160,
  maxOutputLength: 240,
  temperature: 0.8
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

let model = null;
let busy = false;
let conversationCount = 0;

function setStatus(message, ready = false) {
  elements.status.textContent = (ready ? "● " : "● ") + message;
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
  if (!data || !Array.isArray(data.vocab)) {
    throw new Error("ساختار مدل معتبر نیست.");
  }

  const size = data.vocab.length;
  const hidden = data.hidden_size;

  if (!Number.isInteger(size) || size < 2 || size > 10000) {
    throw new Error("اندازه واژگان مدل معتبر نیست.");
  }

  if (!Number.isInteger(hidden) || hidden < 1 || hidden > 512) {
    throw new Error("اندازه لایه پنهان معتبر نیست.");
  }

  const expected = {
    Wx: size * hidden,
    Wh: hidden * hidden,
    bh: hidden,
    Wy: hidden * size,
    by: size
  };

  for (const [name, length] of Object.entries(expected)) {
    if (
      !Array.isArray(data[name]) ||
      data[name].length !== length ||
      !data[name].every(Number.isFinite)
    ) {
      throw new Error("وزن " + name + " معتبر نیست.");
    }
  }

  if (new Set(data.vocab).size !== size) {
    throw new Error("کاراکترهای تکراری در واژگان مدل وجود دارند.");
  }

  return {
    ...data,
    charToIndex: new Map(
      data.vocab.map((char, index) => [char, index])
    )
  };
}

async function loadModel() {
  setStatus("در حال بارگذاری مدل...");

  try {
    const response = await fetch(CONFIG.modelPath + "?v=" + Date.now());

    if (!response.ok) {
      throw new Error("فایل مدل پیدا نشد.");
    }

    const data = await response.json();

    model = validateModel(data);

    setStatus("مدل عصبی آماده است", true);
    return true;

  } catch (error) {
    model = null;

    setStatus("مدل هنوز آموزش ندیده است");
    console.warn("Krypton AI:", error.message);

    return false;
  }
}

function predictNext(hiddenState) {
  const size = model.vocab.length;
  const hidden = model.hidden_size;

  const logits = new Float64Array(size);
  let maximum = -Infinity;

  for (let i = 0; i < size; i++) {
    let value = model.by[i];

    for (let j = 0; j < hidden; j++) {
      value +=
        hiddenState[j] *
        model.Wy[j * size + i];
    }

    value /= CONFIG.temperature;

    logits[i] = value;

    if (value > maximum) {
      maximum = value;
    }
  }

  const probabilities = new Float64Array(size);
  let total = 0;

  for (let i = 0; i < size; i++) {
    probabilities[i] = Math.exp(logits[i] - maximum);
    total += probabilities[i];
  }

  if (!Number.isFinite(total) || total <= 0) {
    return Math.floor(Math.random() * size);
  }

  let random = Math.random() * total;

  for (let i = 0; i < size; i++) {
    random -= probabilities[i];

    if (random <= 0) {
      return i;
    }
  }

  return size - 1;
}

function generateText(input, maxLength = CONFIG.maxOutputLength) {
  if (!model) {
    throw new Error("مدل هنوز آموزش داده نشده است.");
  }

  const size = model.vocab.length;
  const hidden = model.hidden_size;

  const state = new Float64Array(hidden);
  const characters = Array.from(input).slice(-80);

  if (characters.length === 0) {
    characters.push(model.vocab[0]);
  }

  function processCharacter(char) {
    const index = model.charToIndex.get(char);

    if (index === undefined) {
      return;
    }

    const nextState = new Float64Array(hidden);

    for (let j = 0; j < hidden; j++) {
      let value = model.bh[j];

      value += model.Wx[index * hidden + j];

      for (let k = 0; k < hidden; k++) {
        value +=
          state[k] *
          model.Wh[k * hidden + j];
      }

      nextState[j] = Math.tanh(value);
    }

    state.set(nextState);
  }

  for (const char of characters) {
    processCharacter(char);
  }

  let output = "";

  for (let i = 0; i < maxLength; i++) {
    const nextIndex = predictNext(state);
    const nextCharacter = model.vocab[nextIndex];

    output += nextCharacter;
    processCharacter(nextCharacter);
  }

  return output.trim();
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
      "مدل عصبی Krypton AI هنوز آموزش داده نشده است. ابتدا باید سیستم آموزش را راه‌اندازی کنیم."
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
    const response = generateText(
      input.slice(-CONFIG.maxInputLength)
    );

    responseElement.textContent =
      response || "مدل هنوز خروجی قابل نمایش تولید نکرده است.";

  } catch (error) {
    responseElement.textContent =
      "خطا در اجرای مدل: " + error.message;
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
