const state = {
  latestFrameUrl: null,
  latestRecognition: null,
};

const reasonLabels = {
  plate_not_recognized: "номер не распознан",
  plate_not_allowed: "номер отсутствует в базе",
  already_inside: "машина уже внутри",
  entry_allowed: "въезд разрешён",
  exit_allowed: "выезд разрешён",
  exit_without_active_session: "выезд разрешён без активной сессии",
};

const directionLabels = {
  entry: "въезд",
  exit: "выезд",
};

function initDashboard() {
  refreshDashboard();
  bindVehicleForm();
  bindUploadForms();
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", initDashboard);
} else {
  initDashboard();
}

async function refreshDashboard() {
  const response = await fetch("/api/dashboard");
  const data = await response.json();

  document.querySelector("#inside-count").textContent = data.stats.inside_count;
  document.querySelector("#allowed-count").textContent = data.stats.allowed_count;
  document.querySelector("#events-today").textContent = data.stats.events_today;
  document.querySelector("#denied-today").textContent = data.stats.denied_today;

  renderAllowedVehicles(data.allowed_vehicles);
  renderActiveSessions(data.active_sessions);
  renderSessionHistory(data.recent_sessions);
  renderDeniedEvents(data.denied_events);
}

function bindVehicleForm() {
  const form = document.querySelector("#vehicle-form");
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const input = form.elements.plate;
    const response = await fetch("/api/vehicles", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ plate: input.value }),
    });

    const payload = await response.json();
    if (!response.ok) {
      showToast(payload.detail || "Не удалось добавить номер.", "error");
      return;
    }

    input.value = "";
    showToast(`Номер ${payload.plate} добавлен в базу.`, "success");
    refreshDashboard();
  });
}

function bindUploadForms() {
  document.querySelectorAll(".upload-card").forEach((form) => {
    const picker = form.querySelector("input[type='file']");
    const pickerLabel = form.querySelector(".file-picker span");
    picker.addEventListener("change", () => {
      pickerLabel.textContent = picker.files[0]?.name || "Выбрать видео";
    });

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      const file = picker.files[0];
      if (!file) {
        showToast("Сначала выберите видео.", "error");
        return;
      }

      const direction = form.dataset.direction;
      const formData = new FormData();
      formData.append("file", file);
      toggleBusy(true);

      try {
        const response = await fetch(`/api/process/${direction}`, {
          method: "POST",
          body: formData,
        });
        const payload = await response.json();
        if (!response.ok) {
          showToast(payload.detail || "Не удалось обработать видео.", "error");
          return;
        }

        state.latestFrameUrl = payload.frame_url;
        state.latestRecognition = payload;
        renderLatestRecognition(payload);
        document.querySelector("#detector-pill").textContent =
          `Детектор: ${payload.detector_mode === "yolo11" ? "YOLO11" : "fallback"}`;

        const statusText = payload.allowed ? "Шлагбаум открыт" : "Доступ не разрешён";
        const plateText = payload.plate ? ` · ${payload.plate}` : "";
        const duplicateText = payload.duplicate ? " · дубль подавлен" : "";
        showToast(`${statusText}${plateText}${duplicateText}`, payload.allowed ? "success" : "error");
        refreshDashboard();
      } finally {
        toggleBusy(false);
      }
    });
  });
}

function renderAllowedVehicles(items) {
  const root = document.querySelector("#allowed-vehicles");
  root.innerHTML = "";
  if (!items.length) {
    root.innerHTML = `<span class="muted">База пока пустая</span>`;
    return;
  }

  items.forEach((item) => {
    const chip = document.createElement("div");
    chip.className = "vehicle-chip";
    chip.innerHTML = `
      <span>${item.plate}</span>
      <button type="button" aria-label="Удалить номер">×</button>
    `;
    chip.querySelector("button").addEventListener("click", async () => {
      await fetch(`/api/vehicles/${item.id}`, { method: "DELETE" });
      refreshDashboard();
    });
    root.appendChild(chip);
  });
}

function renderActiveSessions(items) {
  const root = document.querySelector("#active-sessions");
  root.innerHTML = items.length
    ? items.map((item) => `
      <tr>
        <td>${item.plate}</td>
        <td>${formatDate(item.entered_at)}</td>
        <td>${formatDuration(item.duration_seconds)}</td>
      </tr>
    `).join("")
    : emptyRow(3, "Сейчас на парковке никого нет");
}

function renderSessionHistory(items) {
  const root = document.querySelector("#session-history");
  root.innerHTML = items.length
    ? items.map((item) => `
      <tr>
        <td>${item.plate}</td>
        <td>${formatDate(item.entered_at)}</td>
        <td>${item.exited_at ? formatDate(item.exited_at) : "ещё внутри"}</td>
        <td>${formatDuration(item.duration_seconds)}</td>
      </tr>
    `).join("")
    : emptyRow(4, "История пока пуста");
}

function renderDeniedEvents(items) {
  const root = document.querySelector("#denied-events");
  root.innerHTML = items.length
    ? items.map((item) => `
      <tr>
        <td>${item.plate || "—"}</td>
        <td>${directionLabels[item.direction]}</td>
        <td>${reasonLabels[item.reason] || item.reason}</td>
        <td>${formatDate(item.occurred_at)}</td>
      </tr>
    `).join("")
    : emptyRow(4, "Отказов пока нет");
}

function renderLatestRecognition(payload) {
  const image = document.querySelector("#preview-image");
  const empty = document.querySelector("#preview-empty");
  const meta = document.querySelector("#recognition-meta");

  if (payload.frame_url) {
    image.src = `${payload.frame_url}?t=${Date.now()}`;
    image.style.display = "block";
    empty.style.display = "none";
  }

  const plate = payload.plate || "не распознан";
  const confirmations = payload.confirmations ?? 0;
  const confidence = payload.confidence ? `${Math.round(payload.confidence * 100)}%` : "—";
  const resolved = payload.resolved_against_database ? " · уточнён по базе" : "";
  meta.textContent =
    `Номер: ${plate} · подтверждений: ${confirmations} · уверенность: ${confidence}${resolved}`;
}

function emptyRow(colspan, text) {
  return `<tr><td class="muted" colspan="${colspan}">${text}</td></tr>`;
}

function formatDate(value) {
  return new Intl.DateTimeFormat("ru-RU", {
    dateStyle: "short",
    timeStyle: "medium",
  }).format(new Date(value));
}

function formatDuration(totalSeconds) {
  const seconds = Math.max(0, totalSeconds || 0);
  const hours = Math.floor(seconds / 3600);
  const minutes = Math.floor((seconds % 3600) / 60);
  const remainingSeconds = seconds % 60;
  return [hours, minutes, remainingSeconds]
    .map((part) => String(part).padStart(2, "0"))
    .join(":");
}

function showToast(message, kind) {
  const toast = document.querySelector("#toast");
  toast.textContent = message;
  toast.className = `toast visible ${kind}`;
  window.clearTimeout(toast._timer);
  toast._timer = window.setTimeout(() => {
    toast.className = "toast";
  }, 3200);
}

function toggleBusy(visible) {
  document.querySelector("#busy-overlay").classList.toggle("visible", visible);
}
