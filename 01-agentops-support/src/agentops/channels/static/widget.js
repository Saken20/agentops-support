/* AgentOps web chat widget: vanilla JS, no build step.
   Usage: <div id="agentops-chat"></div><script src="/static/widget.js" data-api=""></script> */
(function () {
  "use strict";
  var script = document.currentScript;
  var API = (script && script.dataset.api) || "";
  var UI = {
    kk: { title: "Қолдау қызметі", placeholder: "Хабарлама жазыңыз…", send: "Жіберу",
          sources: "Дереккөздер", escalated: "Операторға жіберілді", operator: "Оператор",
          reset: "Жаңа диалог", error: "Қате. Қайталап көріңіз.", typing: "Жауап жазылуда…" },
    ru: { title: "Поддержка", placeholder: "Напишите сообщение…", send: "Отправить",
          sources: "Источники", escalated: "Передано оператору", operator: "Оператор",
          reset: "Новый диалог", error: "Ошибка. Попробуйте ещё раз.", typing: "Печатает…" },
    en: { title: "Support", placeholder: "Type a message…", send: "Send",
          sources: "Sources", escalated: "Escalated to an operator", operator: "Operator",
          reset: "New conversation", error: "Error. Please try again.", typing: "Typing…" }
  };
  var state = {
    lang: localStorage.getItem("agentops.lang") || "ru",
    participant: localStorage.getItem("agentops.participant") || "",
    // server-issued: binds the conversation id and the logged-in participant
    token: localStorage.getItem("agentops.token") || "",
    cid: localStorage.getItem("agentops.cid") || "",
    after: null,
    busy: false
  };

  function resetConversation() {
    state.token = ""; state.cid = ""; state.after = null;
    localStorage.removeItem("agentops.token");
    localStorage.removeItem("agentops.cid");
  }
  function el(tag, cls, text) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text != null) n.textContent = text;  // textContent: never inject HTML from answers
    return n;
  }

  var root = document.getElementById("agentops-chat") || document.body.appendChild(el("div"));
  root.classList.add("ao-chat");
  var header = el("div", "ao-header");
  var title = el("span", "ao-title");
  var langs = el("span", "ao-langs");
  ["kk", "ru", "en"].forEach(function (code) {
    var b = el("button", "ao-lang", code.toUpperCase());
    b.type = "button";
    b.dataset.lang = code;
    b.onclick = function () { setLang(code); };
    langs.appendChild(b);
  });
  var resetBtn = el("button", "ao-reset");
  resetBtn.type = "button";
  resetBtn.onclick = function () {
    resetConversation();
    log.textContent = "";
  };
  header.append(title, langs, resetBtn);
  var log = el("div", "ao-log");
  log.setAttribute("aria-live", "polite");
  var form = el("form", "ao-form");
  var input = el("input", "ao-input");
  input.autocomplete = "off";
  var sendBtn = el("button", "ao-send");
  sendBtn.type = "submit";
  form.append(input, sendBtn);
  root.append(header, log, form);

  function setLang(code) {
    state.lang = code;
    localStorage.setItem("agentops.lang", code);
    var t = UI[code];
    title.textContent = t.title;
    input.placeholder = t.placeholder;
    sendBtn.textContent = t.send;
    resetBtn.textContent = t.reset;
    Array.prototype.forEach.call(langs.children, function (b) {
      b.classList.toggle("active", b.dataset.lang === code);
    });
  }

  function bubble(kind, text, meta) {
    var b = el("div", "ao-msg ao-" + kind);
    if (meta) b.appendChild(el("div", "ao-meta", meta));
    b.appendChild(el("div", "ao-text", text));
    log.appendChild(b);
    log.scrollTop = log.scrollHeight;
    return b;
  }

  function renderTurn(res) {
    var t = UI[state.lang];
    if (!res.answer) return;  // handoff: an operator will answer via polling
    var b = bubble("bot", res.answer);
    if (res.citations && res.citations.length) {
      var src = el("div", "ao-sources", t.sources + ": ");
      res.citations.forEach(function (c, i) {
        src.appendChild(el("span", "ao-cite", (i ? ", " : "") + "[" + c.article_id + "] " + c.title));
      });
      b.appendChild(src);
    }
    if (res.escalated) b.appendChild(el("div", "ao-badge", t.escalated));
  }

  async function send(text) {
    state.busy = true;
    sendBtn.disabled = true;
    bubble("user", text);
    var typing = bubble("typing", UI[state.lang].typing);
    try {
      var r = await fetch(API + "/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(state.token
          ? { conversation_token: state.token, text: text, language: state.lang }
          : { text: text, participant_id: state.participant || null, language: state.lang })
      });
      if (r.status === 401) resetConversation();  // server restarted with a new secret
      if (!r.ok) throw new Error("HTTP " + r.status);
      typing.remove();
      var res = await r.json();
      state.token = res.conversation_token; state.cid = res.conversation_id;
      localStorage.setItem("agentops.token", state.token);
      localStorage.setItem("agentops.cid", state.cid);
      renderTurn(res);
    } catch (e) {
      typing.remove();
      bubble("error", UI[state.lang].error);
    } finally {
      state.busy = false;
      sendBtn.disabled = false;
    }
  }

  async function poll() {
    if (!state.token) return;
    try {
      var url = API + "/api/conversations/" + encodeURIComponent(state.cid) + "/messages";
      if (state.after) url += "?after=" + encodeURIComponent(state.after);
      var r = await fetch(url, { headers: { "X-Conversation-Token": state.token } });
      if (r.ok) {
        (await r.json()).forEach(function (m) {
          bubble("operator", m.text, UI[state.lang].operator + (m.operator ? " · " + m.operator : ""));
          state.after = m.created_at;
        });
      }
    } catch (e) { /* offline: try again on the next tick */ }
  }

  form.addEventListener("submit", function (ev) {
    ev.preventDefault();
    var text = input.value.trim();
    if (!text || state.busy) return;
    input.value = "";
    send(text);
  });

  window.AgentOpsChat = {
    setParticipant: function (id) {
      state.participant = id || "";
      localStorage.setItem("agentops.participant", state.participant);
      resetConversation();  // identity is bound to the conversation token
      log.textContent = "";
    },
    setLang: setLang,
    state: state
  };
  setLang(UI[state.lang] ? state.lang : "ru");
  setInterval(poll, 3000);
})();
