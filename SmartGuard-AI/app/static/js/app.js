(function () {
  "use strict";

  const VIEW_META = {
    dashboard: {
      title: "Dashboard",
      subtitle: "Overview of local detection activity, model readiness, and recent scans",
    },
    email: {
      title: "Email Scanner",
      subtitle: "Local TF-IDF + LogisticRegression analysis of subject, sender, and body",
    },
    sms: {
      title: "SMS Scanner",
      subtitle: "Local TF-IDF + LogisticRegression analysis of SMS text messages",
    },
    url: {
      title: "URL Scanner",
      subtitle: "Strict local lexical & structural inspection (URLs are never opened or fetched)",
    },
    history: {
      title: "Detection History",
      subtitle: "Metadata-only scan log — raw message text and URLs are never stored",
    },
    metrics: {
      title: "Model Performance",
      subtitle: "Offline held-out test set metrics vs. live detection context",
    },
  };

  let currentHistoryFilter = "all";

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function clearNode(node) {
    while (node.firstChild) {
      node.removeChild(node.firstChild);
    }
  }

  function formatPercent(val, digits = 1) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "N/A";
    return `${(Number(val) * 100).toFixed(digits)}%`;
  }

  function formatTimestamp(isoStr) {
    if (!isoStr) return "--";
    const d = new Date(isoStr);
    if (Number.isNaN(d.getTime())) return String(isoStr);
    return d.toISOString().replace("T", " ").replace("Z", " UTC");
  }

  function riskBadgeClass(riskCategory) {
    const key = String(riskCategory || "uncertain").toLowerCase();
    if (key === "low") return "badge badge-low";
    if (key === "medium") return "badge badge-medium";
    if (key === "high") return "badge badge-high";
    return "badge badge-uncertain";
  }

  function predictionBadgeClass(prediction) {
    const p = String(prediction || "").toLowerCase();
    if (p === "spam" || p === "phishing") return "badge badge-high";
    if (p === "legitimate" || p === "ham") return "badge badge-low";
    return "badge badge-uncertain";
  }

  async function apiFetch(url, options = {}) {
    const resp = await fetch(url, {
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      ...options,
    });
    let data = {};
    try {
      data = await resp.json();
    } catch (_e) {
      data = {};
    }
    if (!resp.ok) {
      const msg = data.error || `Request failed with status ${resp.status}.`;
      const err = new Error(msg);
      err.status = resp.status;
      err.payload = data;
      throw err;
    }
    return data;
  }

  /* Navigation */
  function switchView(viewName) {
    if (!VIEW_META[viewName]) return;

    document.querySelectorAll(".view").forEach((sec) => {
      sec.hidden = sec.id !== `view-${viewName}`;
    });
    document.querySelectorAll(".nav-item").forEach((btn) => {
      const active = btn.dataset.view === viewName;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    });

    document.getElementById("view-title").textContent = VIEW_META[viewName].title;
    document.getElementById("view-subtitle").textContent = VIEW_META[viewName].subtitle;

    // Close mobile sidebar if open
    const sidebar = document.getElementById("sidebar");
    const toggle = document.getElementById("menu-toggle");
    sidebar.classList.remove("open");
    toggle.setAttribute("aria-expanded", "false");

    if (viewName === "dashboard") loadDashboard();
    if (viewName === "history") loadHistory(currentHistoryFilter);
    if (viewName === "metrics") loadMetrics();
  }

  /* Health & Dashboard */
  async function loadHealth() {
    const dot = document.getElementById("sidebar-health-dot");
    const text = document.getElementById("sidebar-health-text");
    const kpiStatus = document.getElementById("kpi-model-status");
    const pillsWrap = document.getElementById("kpi-engine-pills");

    try {
      const data = await apiFetch("/api/health");
      const ok = Boolean(data.models_loaded);
      dot.className = `status-dot ${ok ? "ok" : "degraded"}`;
      text.textContent = ok ? "All 3 models ready" : "Models degraded";
      kpiStatus.textContent = ok ? "Ready" : "Degraded";
      kpiStatus.className = `kpi-value ${ok ? "text-ok" : "text-danger"}`;

      clearNode(pillsWrap);
      const engines = data.engines || {};
      ["email", "sms", "url"].forEach((k) => {
        const up = Boolean(engines[k]);
        pillsWrap.appendChild(
          el("span", `pill ${up ? "ok" : "degraded"}`, `${k.toUpperCase()}: ${up ? "OK" : "Down"}`)
        );
      });
    } catch (_err) {
      dot.className = "status-dot degraded";
      text.textContent = "Health check failed";
      kpiStatus.textContent = "Unavailable";
      kpiStatus.className = "kpi-value text-danger";
    }
  }

  async function loadDashboard() {
    loadHealth();
    try {
      const data = await apiFetch("/api/history?limit=200");
      const records = Array.isArray(data.history) ? data.history : [];
      const summary = data.summary || {};
      const byType = summary.by_input_type || {};
      const byRisk = summary.by_risk_category || {};

      document.getElementById("kpi-total-scans").textContent = String(summary.total_scans ?? records.length);
      document.getElementById("kpi-by-type").textContent =
        `Email: ${byType.email || 0} \u2022 SMS: ${byType.sms || 0} \u2022 URL: ${byType.url || 0}`;

      const spamCount = records.filter((r) => String(r.prediction).toLowerCase() === "spam").length;
      const phishingCount = records.filter((r) => String(r.prediction).toLowerCase() === "phishing").length;
      document.getElementById("kpi-spam-count").textContent = String(spamCount);
      document.getElementById("kpi-phishing-count").textContent = String(phishingCount);

      renderRiskDistribution(byRisk, summary.total_scans || 0);
      renderHistoryTableRows(document.getElementById("dashboard-recent-tbody"), records.slice(0, 8), true);
    } catch (_err) {
      const tbody = document.getElementById("dashboard-recent-tbody");
      clearNode(tbody);
      const tr = el("tr");
      tr.appendChild(el("td", "empty-cell", "Could not load dashboard history."));
      tr.firstChild.colSpan = 6;
      tbody.appendChild(tr);
    }
  }

  function renderRiskDistribution(byRisk, total) {
    const container = document.getElementById("dashboard-risk-bars");
    clearNode(container);
    const categories = ["Low", "Medium", "High", "Uncertain"];
    const denom = total > 0 ? total : 1;

    categories.forEach((cat) => {
      const count = byRisk[cat] || 0;
      const pct = Math.round((count / denom) * 100);
      const row = el("div", "bar-row");
      row.appendChild(el("span", "bar-name", cat));

      const track = el("div", "progress-track");
      const fill = el("div", `progress-fill ${cat.toLowerCase()}`);
      fill.style.width = `${pct}%`;
      track.appendChild(fill);
      row.appendChild(track);

      row.appendChild(el("span", "bar-val", `${count} (${pct}%)`));
      container.appendChild(row);
    });
  }

  /* Shared Detection Result Renderer */
  function renderDetectionResult(slot, result) {
    clearNode(slot);
    const card = el("article", "card result-card");

    // Top summary row
    const top = el("div", "result-top");
    const left = el("div");
    left.appendChild(el("div", "kpi-label", `${String(result.input_type || "").toUpperCase()} Detection Result`));
    left.appendChild(el("div", "prediction-title", result.prediction || "uncertain"));
    top.appendChild(left);

    const badges = el("div", "form-actions");
    badges.appendChild(el("span", predictionBadgeClass(result.prediction), `Prediction: ${result.prediction}`));
    badges.appendChild(el("span", riskBadgeClass(result.risk_category), `Risk: ${result.risk_category}`));
    top.appendChild(badges);
    card.appendChild(top);

    // Safety / Low-risk & URL 56.67% recall reminders
    const riskCat = String(result.risk_category || "").toLowerCase();
    if (riskCat === "low") {
      const lowWarn = el(
        "div",
        "alert alert-warn",
        "Important: A Low-risk classification does NOT guarantee safety or benign intent. Always verify unexpected requests independently."
      );
      card.appendChild(lowWarn);
    }
    if (String(result.input_type || "").toLowerCase() === "url") {
      const urlRecallWarn = el(
        "div",
        "alert alert-warn",
        "URL Model Limitation: Offline test phishing recall is 56.67%. Malicious URLs using HTTPS or clean-looking domains may be missed."
      );
      card.appendChild(urlRecallWarn);
    }

    // Meters: Model Confidence vs Heuristic Risk Score
    const meters = el("div", "result-meters");

    const confBox = el("div", "meter-box");
    const confHeader = el("div", "meter-header");
    confHeader.appendChild(el("span", "meter-label", "Model Confidence"));
    const confPctText = result.model_confidence !== null && result.model_confidence !== undefined
      ? formatPercent(result.model_confidence, 2)
      : "Unassessed";
    confHeader.appendChild(el("span", "meter-val", confPctText));
    confBox.appendChild(confHeader);
    const confTrack = el("div", "progress-track");
    const confFill = el("div", "progress-fill");
    confFill.style.width = result.model_confidence ? `${Math.min(100, Math.max(0, result.model_confidence * 100))}%` : "0%";
    confTrack.appendChild(confFill);
    confBox.appendChild(confTrack);
    confBox.appendChild(el("div", "meter-note", "Raw model probability — NOT a safety guarantee."));
    meters.appendChild(confBox);

    const riskBox = el("div", "meter-box");
    const riskHeader = el("div", "meter-header");
    riskHeader.appendChild(el("span", "meter-label", "Heuristic Risk Score"));
    const scoreVal = typeof result.risk_score === "number" ? result.risk_score.toFixed(1) : "0.0";
    riskHeader.appendChild(el("span", "meter-val", `${scoreVal} / 100`));
    riskBox.appendChild(riskHeader);
    const riskTrack = el("div", "progress-track");
    const riskFill = el("div", `progress-fill ${riskCat}`);
    riskFill.style.width = `${Math.min(100, Math.max(0, Number(result.risk_score || 0)))}%`;
    riskTrack.appendChild(riskFill);
    riskBox.appendChild(riskTrack);
    riskBox.appendChild(el("div", "meter-note", `Category: ${result.risk_category || "Uncertain"}`));
    meters.appendChild(riskBox);

    card.appendChild(meters);

    // Explanation summary
    const explanation = result.explanation || {};
    if (explanation.summary) {
      const sumBox = el("div");
      sumBox.appendChild(el("h4", "subhead", "Analysis Summary"));
      sumBox.appendChild(el("p", "muted-text", explanation.summary));
      card.appendChild(sumBox);
    }

    // Model Evidence
    const evidence = explanation.model_evidence || {};
    const topFeatures = Array.isArray(evidence.top_features) ? evidence.top_features : [];
    const evSection = el("div");
    evSection.appendChild(
      el(
        "h4",
        "subhead",
        `Model Evidence (Top Features — Active: ${evidence.active_feature_count ?? 0})`
      )
    );
    if (topFeatures.length > 0) {
      const list = el("div", "evidence-list");
      const maxAbs = Math.max(
        0.0001,
        ...topFeatures.map((f) => Math.abs(Number(f.contribution || 0)))
      );
      topFeatures.forEach((feat) => {
        const contrib = Number(feat.contribution || 0);
        const pct = Math.round((Math.abs(contrib) / maxAbs) * 100);
        const isThreat = feat.direction === "increases_threat" || contrib > 0;
        const row = el("div", "bar-row");
        row.appendChild(el("span", "bar-name", feat.feature));
        const track = el("div", "progress-track");
        const fill = el("div", `progress-fill ${isThreat ? "high" : "low"}`);
        fill.style.width = `${pct}%`;
        track.appendChild(fill);
        row.appendChild(track);
        row.appendChild(el("span", "bar-val", `${contrib >= 0 ? "+" : ""}${contrib.toFixed(3)}`));
        list.appendChild(row);
      });
      evSection.appendChild(list);
    } else {
      evSection.appendChild(el("p", "muted-text", "No active model features extracted."));
    }
    card.appendChild(evSection);

    // Rule Indicators
    const rules = Array.isArray(explanation.rule_indicators) ? explanation.rule_indicators : [];
    const ruleSection = el("div");
    ruleSection.appendChild(el("h4", "subhead", `Heuristic Rule Indicators (${rules.length})`));
    if (rules.length > 0) {
      const rList = el("div", "rules-list");
      rules.forEach((r) => {
        const item = el("div", "rule-item");
        const head = el("div", "rule-head");
        head.appendChild(el("span", "rule-name", r.rule || "rule"));
        const sev = String(r.severity || "low").toLowerCase();
        head.appendChild(el("span", riskBadgeClass(sev), `${sev.toUpperCase()} (+${r.score_weight ?? 0})`));
        item.appendChild(head);
        item.appendChild(el("p", "muted-text", r.detail || ""));
        rList.appendChild(item);
      });
      ruleSection.appendChild(rList);
    } else {
      ruleSection.appendChild(el("p", "muted-text", "No heuristic rule indicators triggered."));
    }
    card.appendChild(ruleSection);

    // Limitations & Warnings
    const lim = result.limitations || {};
    const limSection = el("div");
    limSection.appendChild(el("h4", "subhead", "Limitations & Confidence Notes"));
    if (lim.confidence_note) limSection.appendChild(el("p", "muted-text", lim.confidence_note));
    if (lim.limitation_note) {
      const p = el("p", "muted-text", lim.limitation_note);
      p.style.marginTop = "0.35rem";
      limSection.appendChild(p);
    }
    if (Array.isArray(lim.uncertainty_reasons) && lim.uncertainty_reasons.length > 0) {
      const ul = el("ul", "muted-text");
      ul.style.margin = "0.4rem 0 0 1.2rem";
      lim.uncertainty_reasons.forEach((reason) => ul.appendChild(el("li", null, reason)));
      limSection.appendChild(ul);
    }
    card.appendChild(limSection);

    // Feedback controls
    const fbBox = el("div", "feedback-box");
    const fbLabel = el(
      "span",
      "muted-text",
      result.detection_id
        ? `Detection #${result.detection_id} — Was this prediction helpful?`
        : "Feedback unavailable (scan was not saved to history)."
    );
    fbBox.appendChild(fbLabel);

    if (result.detection_id) {
      const fbActions = el("div", "feedback-actions");
      const options = [
        { key: "accurate", label: "Accurate" },
        { key: "false_positive", label: "False Positive" },
        { key: "false_negative", label: "False Negative" },
      ];
      options.forEach((opt) => {
        const btn = el("button", "btn btn-ghost btn-sm", opt.label);
        btn.type = "button";
        btn.addEventListener("click", async () => {
          fbActions.querySelectorAll("button").forEach((b) => (b.disabled = true));
          try {
            await apiFetch("/api/feedback", {
              method: "POST",
              body: JSON.stringify({ detection_id: result.detection_id, feedback: opt.key }),
            });
            fbLabel.textContent = `Feedback recorded: "${opt.label}" for Detection #${result.detection_id}.`;
            fbLabel.className = "text-ok";
          } catch (err) {
            fbActions.querySelectorAll("button").forEach((b) => (b.disabled = false));
            fbLabel.textContent = err.message || "Could not submit feedback.";
            fbLabel.className = "text-danger";
          }
        });
        fbActions.appendChild(btn);
      });
      fbBox.appendChild(fbActions);
    }
    card.appendChild(fbBox);

    slot.appendChild(card);
  }

  /* Scanner Handlers */
  function setLoadingState(btn, loading) {
    btn.disabled = loading;
    const spinner = btn.querySelector(".btn-spinner");
    if (spinner) spinner.hidden = !loading;
  }

  function showError(elId, msg) {
    const box = document.getElementById(elId);
    box.textContent = msg;
    box.hidden = false;
  }

  function clearError(elId) {
    const box = document.getElementById(elId);
    box.textContent = "";
    box.hidden = true;
  }

  function wireScanners() {
    // Email
    const emailForm = document.getElementById("email-form");
    const emailBtn = document.getElementById("email-submit-btn");
    const emailSlot = document.getElementById("email-result-slot");

    emailForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      clearError("email-error");
      const subject = document.getElementById("email-subject").value;
      const sender = document.getElementById("email-sender").value.trim();
      const body = document.getElementById("email-body").value;
      const saveHistory = document.getElementById("email-save-history").checked;

      if (!subject.trim() && !body.trim()) {
        showError("email-error", "Please enter an email subject or body to analyze.");
        return;
      }

      setLoadingState(emailBtn, true);
      try {
        const payload = { subject, body, save_history: saveHistory };
        if (sender) payload.sender = sender;
        const result = await apiFetch("/api/analyze/email", {
          method: "POST",
          body: JSON.stringify(payload),
        });
        renderDetectionResult(emailSlot, result);
      } catch (err) {
        showError("email-error", err.message);
      } finally {
        setLoadingState(emailBtn, false);
      }
    });

    document.getElementById("email-clear-btn").addEventListener("click", () => {
      emailForm.reset();
      clearError("email-error");
      clearNode(emailSlot);
    });

    // SMS
    const smsForm = document.getElementById("sms-form");
    const smsMsg = document.getElementById("sms-message");
    const smsCounter = document.getElementById("sms-char-counter");
    const smsBtn = document.getElementById("sms-submit-btn");
    const smsSlot = document.getElementById("sms-result-slot");

    smsMsg.addEventListener("input", () => {
      smsCounter.textContent = `${smsMsg.value.length} / 5000`;
    });

    smsForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      clearError("sms-error");
      const message = smsMsg.value;
      const saveHistory = document.getElementById("sms-save-history").checked;

      if (!message.trim()) {
        showError("sms-error", "Please enter an SMS message to analyze.");
        return;
      }

      setLoadingState(smsBtn, true);
      try {
        const result = await apiFetch("/api/analyze/sms", {
          method: "POST",
          body: JSON.stringify({ message, save_history: saveHistory }),
        });
        renderDetectionResult(smsSlot, result);
      } catch (err) {
        showError("sms-error", err.message);
      } finally {
        setLoadingState(smsBtn, false);
      }
    });

    document.getElementById("sms-clear-btn").addEventListener("click", () => {
      smsForm.reset();
      smsCounter.textContent = "0 / 5000";
      clearError("sms-error");
      clearNode(smsSlot);
    });

    // URL
    const urlForm = document.getElementById("url-form");
    const urlBtn = document.getElementById("url-submit-btn");
    const urlSlot = document.getElementById("url-result-slot");

    urlForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      clearError("url-error");
      const url = document.getElementById("url-input").value;
      const saveHistory = document.getElementById("url-save-history").checked;

      if (!url.trim()) {
        showError("url-error", "Please enter a URL to inspect locally.");
        return;
      }

      setLoadingState(urlBtn, true);
      try {
        const result = await apiFetch("/api/analyze/url", {
          method: "POST",
          body: JSON.stringify({ url, save_history: saveHistory }),
        });
        renderDetectionResult(urlSlot, result);
      } catch (err) {
        showError("url-error", err.message);
      } finally {
        setLoadingState(urlBtn, false);
      }
    });

    document.getElementById("url-clear-btn").addEventListener("click", () => {
      urlForm.reset();
      clearError("url-error");
      clearNode(urlSlot);
    });
  }

  /* History View */
  function renderHistoryTableRows(tbody, records, compact = false) {
    clearNode(tbody);
    const colSpan = compact ? 6 : 7;
    if (!records || records.length === 0) {
      const tr = el("tr");
      const td = el("td", "empty-cell", "No detection records found.");
      td.colSpan = colSpan;
      tr.appendChild(td);
      tbody.appendChild(tr);
      return;
    }

    records.forEach((rec) => {
      const tr = el("tr");
      tr.appendChild(el("td", null, `#${rec.id}`));
      tr.appendChild(el("td", null, String(rec.input_type || "").toUpperCase()));

      const predTd = el("td");
      predTd.appendChild(el("span", predictionBadgeClass(rec.prediction), rec.prediction));
      tr.appendChild(predTd);

      if (!compact) {
        tr.appendChild(el("td", null, formatPercent(rec.model_confidence, 1)));
      }

      const scoreTd = el("td", null, Number(rec.risk_score || 0).toFixed(1));
      const riskTd = el("td");
      riskTd.appendChild(el("span", riskBadgeClass(rec.risk_category), rec.risk_category));

      if (compact) {
        tr.appendChild(riskTd);
        tr.appendChild(scoreTd);
      } else {
        tr.appendChild(scoreTd);
        tr.appendChild(riskTd);
      }

      tr.appendChild(el("td", null, formatTimestamp(rec.timestamp)));
      tbody.appendChild(tr);
    });
  }

  async function loadHistory(filter = "all") {
    clearError("history-error");
    const tbody = document.getElementById("history-tbody");
    const qs = filter && filter !== "all" ? `?limit=100&input_type=${encodeURIComponent(filter)}` : "?limit=100";
    try {
      const data = await apiFetch(`/api/history${qs}`);
      renderHistoryTableRows(tbody, data.history || [], false);
    } catch (err) {
      showError("history-error", err.message);
    }
  }

  function wireHistory() {
    document.querySelectorAll(".filter-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        currentHistoryFilter = btn.dataset.filter || "all";
        document.querySelectorAll(".filter-btn").forEach((b) => b.classList.toggle("active", b === btn));
        loadHistory(currentHistoryFilter);
      });
    });

    document.getElementById("history-refresh-btn").addEventListener("click", () => {
      loadHistory(currentHistoryFilter);
    });

    const modal = document.getElementById("confirm-modal");
    document.getElementById("history-clear-btn").addEventListener("click", () => {
      modal.hidden = false;
    });
    document.getElementById("modal-cancel-btn").addEventListener("click", () => {
      modal.hidden = true;
    });
    document.getElementById("modal-confirm-btn").addEventListener("click", async () => {
      modal.hidden = true;
      clearError("history-error");
      try {
        await apiFetch("/api/history", { method: "DELETE" });
        loadHistory(currentHistoryFilter);
      } catch (err) {
        showError("history-error", err.message);
      }
    });
  }

  /* Model Performance View */
  async function loadMetrics() {
    clearError("metrics-error");
    const grid = document.getElementById("metrics-grid");
    try {
      const data = await apiFetch("/api/metrics");
      const summary = data.evaluation_summary || {};
      clearNode(grid);

      const domains = [
        { key: "email", label: "Email Classifier" },
        { key: "sms", label: "SMS Classifier" },
        { key: "url", label: "URL Classifier" },
      ];

      domains.forEach(({ key, label }) => {
        const dom = summary[key];
        const card = el("article", "card metric-card");
        const header = el("div", "card-header");
        header.appendChild(el("h3", null, label));
        if (dom && dom.selected_model) {
          header.appendChild(el("span", "badge badge-info", dom.selected_model));
        }
        card.appendChild(header);

        if (!dom || !dom.test || !dom.selected_model || !dom.test[dom.selected_model]) {
          card.appendChild(el("p", "muted-text", "Offline evaluation metrics not available."));
          grid.appendChild(card);
          return;
        }

        const testMetrics = dom.test[dom.selected_model];
        const splits = dom.split_sizes || {};
        card.appendChild(
          el(
            "p",
            "muted-text",
            `Test Split: ${splits.test ?? "--"} samples (Total dataset: ${splits.total ?? "--"})`
          )
        );

        if (key === "url") {
          card.appendChild(
            el(
              "div",
              "alert alert-warn",
              "Key Limitation: 56.67% offline test phishing recall. Lexical/structural features miss clean-looking or HTTPS phishing URLs."
            )
          );
        }

        // Metric bars
        const bars = el("div", "bar-chart");
        [
          { name: "Accuracy", val: testMetrics.accuracy },
          { name: "Precision", val: testMetrics.precision },
          { name: "Recall", val: testMetrics.recall },
          { name: "F1 Score", val: testMetrics.f1_score },
        ].forEach((m) => {
          const pct = Math.round(Number(m.val || 0) * 1000) / 10;
          const row = el("div", "bar-row");
          row.appendChild(el("span", "bar-name", m.name));
          const track = el("div", "progress-track");
          const fill = el("div", `progress-fill ${key === "url" && m.name === "Recall" ? "medium" : ""}`);
          fill.style.width = `${pct}%`;
          track.appendChild(fill);
          row.appendChild(track);
          row.appendChild(el("span", "bar-val", `${pct.toFixed(2)}%`));
          bars.appendChild(row);
        });
        card.appendChild(bars);

        // Confusion Matrix
        const cmLabeled = testMetrics.confusion_matrix_labeled;
        if (cmLabeled && Array.isArray(cmLabeled.labels) && Array.isArray(cmLabeled.matrix)) {
          const cmWrap = el("div");
          cmWrap.appendChild(el("h4", "subhead", "Test Confusion Matrix (Actual vs. Predicted)"));
          const table = el("table", "confusion-table");
          const thead = el("thead");
          const hRow = el("tr");
          hRow.appendChild(el("th", null, "Actual \\ Pred"));
          cmLabeled.labels.forEach((lbl) => hRow.appendChild(el("th", null, lbl)));
          thead.appendChild(hRow);
          table.appendChild(thead);

          const tbody = el("tbody");
          cmLabeled.matrix.forEach((rowArr, rIdx) => {
            const tr = el("tr");
            tr.appendChild(el("th", null, cmLabeled.labels[rIdx] || String(rIdx)));
            rowArr.forEach((cellVal, cIdx) => {
              tr.appendChild(el("td", rIdx === cIdx ? "cm-diag" : "cm-off", String(cellVal)));
            });
            tbody.appendChild(tr);
          });
          table.appendChild(tbody);
          cmWrap.appendChild(table);
          card.appendChild(cmWrap);
        }

        grid.appendChild(card);
      });
    } catch (err) {
      showError("metrics-error", err.message || "Failed to load evaluation metrics.");
    }
  }

  /* Initialization */
  document.addEventListener("DOMContentLoaded", () => {
    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.addEventListener("click", () => switchView(btn.dataset.view));
    });

    document.querySelectorAll("[data-jump]").forEach((btn) => {
      btn.addEventListener("click", () => switchView(btn.dataset.jump));
    });

    const menuToggle = document.getElementById("menu-toggle");
    const sidebar = document.getElementById("sidebar");
    menuToggle.addEventListener("click", () => {
      const open = sidebar.classList.toggle("open");
      menuToggle.setAttribute("aria-expanded", open ? "true" : "false");
    });

    wireScanners();
    wireHistory();
    loadDashboard();
  });
})();
