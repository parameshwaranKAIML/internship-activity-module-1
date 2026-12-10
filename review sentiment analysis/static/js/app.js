document.addEventListener("DOMContentLoaded", () => {
  const navToggle = document.getElementById("nav-toggle");
  const primaryNav = document.getElementById("primary-nav");
  const navLinks = document.querySelectorAll(".nav-link");

  const form = document.getElementById("sentiment-form");
  const reviewInput = document.getElementById("review-input");
  const charCounter = document.getElementById("char-counter");
  const analyzeBtn = document.getElementById("analyze-btn");
  const btnText = analyzeBtn.querySelector(".btn-text");
  const errorBanner = document.getElementById("error-banner");

  const analyzerGrid = document.querySelector(".analyzer-grid");
  const resultSection = document.getElementById("result-section");
  const predictedLabel = document.getElementById("predicted-label");
  const sentimentBadge = document.getElementById("sentiment-badge");
  const probabilitiesList = document.getElementById("probabilities-list");
  const submittedReview = document.getElementById("submitted-review");

  const sampleButtons = document.querySelectorAll("[data-sample]");
  const clearBtn = document.getElementById("clear-btn");

  const MAX_CHARS = 5000;
  const SENTIMENT_CLASSES = ["positive", "neutral", "negative"];

  function updateCharCounter() {
    const count = reviewInput.value.length;
    charCounter.textContent = `${count} / ${MAX_CHARS} characters`;
  }

  function showError(message) {
    errorBanner.textContent = message;
    errorBanner.hidden = false;
  }

  function clearError() {
    errorBanner.textContent = "";
    errorBanner.hidden = true;
  }

  function setLoading(isLoading) {
    analyzeBtn.disabled = isLoading;
    analyzeBtn.classList.toggle("is-loading", isLoading);
    btnText.textContent = isLoading ? "Analyzing..." : "Analyze Sentiment";
  }

  function renderResult(data) {
    const sentiment = String(data.sentiment || "").toLowerCase();
    const probabilities = data.probabilities || {};

    resultSection.classList.remove(
      "sentiment-positive",
      "sentiment-negative",
      "sentiment-neutral"
    );

    if (SENTIMENT_CLASSES.includes(sentiment)) {
      resultSection.classList.add(`sentiment-${sentiment}`);
    }

    predictedLabel.textContent = sentiment || "Unknown";
    sentimentBadge.textContent = sentiment || "Unknown";
    submittedReview.textContent = data.review ?? reviewInput.value;

    probabilitiesList.innerHTML = "";

    const orderedLabels = [
      ...SENTIMENT_CLASSES.filter((label) => Object.prototype.hasOwnProperty.call(probabilities, label)),
      ...Object.keys(probabilities).filter((label) => !SENTIMENT_CLASSES.includes(label)),
    ];

    orderedLabels.forEach((label) => {
      const prob = Number(probabilities[label]);
      const safeProb = Number.isFinite(prob) ? Math.max(0, Math.min(1, prob)) : 0;
      const pct = `${(safeProb * 100).toFixed(1)}%`;

      const row = document.createElement("div");
      row.className = "prob-row";

      const meta = document.createElement("div");
      meta.className = "prob-meta";

      const nameEl = document.createElement("span");
      nameEl.className = "prob-name";
      nameEl.textContent = label;

      const valueEl = document.createElement("span");
      valueEl.className = "prob-value";
      valueEl.textContent = pct;

      meta.appendChild(nameEl);
      meta.appendChild(valueEl);

      const track = document.createElement("div");
      track.className = "progress-track";

      const fill = document.createElement("div");
      fill.className = `progress-fill ${SENTIMENT_CLASSES.includes(label) ? label : "neutral"}`;
      fill.style.width = pct;
      fill.setAttribute("role", "progressbar");
      fill.setAttribute("aria-label", `${label} probability`);
      fill.setAttribute("aria-valuemin", "0");
      fill.setAttribute("aria-valuemax", "100");
      fill.setAttribute("aria-valuenow", (safeProb * 100).toFixed(1));

      track.appendChild(fill);
      row.appendChild(meta);
      row.appendChild(track);
      probabilitiesList.appendChild(row);
    });

    analyzerGrid.classList.add("has-result");
    resultSection.hidden = false;
  }

  // Mobile navigation toggle
  if (navToggle && primaryNav) {
    navToggle.addEventListener("click", () => {
      const isOpen = primaryNav.classList.toggle("is-open");
      navToggle.setAttribute("aria-expanded", String(isOpen));
    });

    navLinks.forEach((link) => {
      link.addEventListener("click", () => {
        primaryNav.classList.remove("is-open");
        navToggle.setAttribute("aria-expanded", "false");
      });
    });
  }

  // Character counter & input error clearing
  reviewInput.addEventListener("input", () => {
    updateCharCounter();
    if (!errorBanner.hidden) {
      clearError();
    }
  });

  // Sample quick-fill buttons
  sampleButtons.forEach((button) => {
    button.addEventListener("click", () => {
      reviewInput.value = button.getAttribute("data-sample") || "";
      updateCharCounter();
      clearError();
      reviewInput.focus();
    });
  });

  // Clear button
  if (clearBtn) {
    clearBtn.addEventListener("click", () => {
      reviewInput.value = "";
      updateCharCounter();
      clearError();
      resultSection.hidden = true;
      analyzerGrid.classList.remove("has-result");
      reviewInput.focus();
    });
  }

  // Form submission
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    clearError();

    const review = reviewInput.value;
    if (!review.trim()) {
      showError("Please enter a customer review before analyzing.");
      reviewInput.focus();
      return;
    }

    setLoading(true);

    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ review }),
      });

      let data = {};
      try {
        data = await response.json();
      } catch {
        data = {};
      }

      if (!response.ok) {
        const message = data.error || `Request failed with status ${response.status}.`;
        showError(message);
        return;
      }

      renderResult(data);
    } catch {
      showError("Unable to reach the sentiment analysis service. Please try again.");
    } finally {
      setLoading(false);
    }
  });

  updateCharCounter();
});
