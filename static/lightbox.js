// Reusable accessible image lightbox / zoom modal for Teton County Water Explorer.
// Zero external dependencies, zero emojis, Tufte warm-paper editorial aesthetic.

let modalEl = null;
let open = false;
let zoomed = false;
let galleryItems = [];
let activeIndex = 0;
let lastFocusedEl = null;
let keydownBound = false;

const boundRoots = new WeakMap();

function ensureModal() {
  if (typeof document === "undefined") return null;
  if (modalEl && modalEl.isConnected) return modalEl;

  const el = document.createElement("div");
  el.id = "etw-lightbox";
  el.className = "lb-backdrop is-hidden";
  el.setAttribute("role", "dialog");
  el.setAttribute("aria-modal", "true");
  el.setAttribute("aria-labelledby", "lb-title");
  el.innerHTML = `
    <div class="lb-dialog" role="document">
      <div class="lb-head">
        <div class="lb-head-text">
          <span id="lb-counter" class="lb-counter num"></span>
          <h2 id="lb-title" class="lb-title"></h2>
        </div>
        <div class="lb-controls">
          <button type="button" id="lb-btn-prev" class="lb-btn" aria-label="Previous figure">← Prev</button>
          <button type="button" id="lb-btn-next" class="lb-btn" aria-label="Next figure">Next →</button>
          <button type="button" id="lb-btn-zoom" class="lb-btn num" aria-pressed="false" title="Toggle 1x fit and 2x zoom (Z)">2× Zoom</button>
          <a id="lb-link-raw" class="lb-btn lb-link" href="#" target="_blank" rel="noopener">Open PNG →</a>
          <button type="button" id="lb-btn-close" class="lb-btn lb-btn-close" aria-label="Close figure viewer">Close ×</button>
        </div>
      </div>
      <div id="lb-stage" class="lb-stage">
        <img id="lb-img" class="lb-img" src="" alt="">
      </div>
      <div id="lb-caption" class="lb-caption"></div>
    </div>
  `;

  el.addEventListener("click", (ev) => {
    if (ev.target === el) {
      closeLightbox();
    }
  });

  el.querySelector("#lb-btn-close")?.addEventListener("click", () => closeLightbox());
  el.querySelector("#lb-btn-prev")?.addEventListener("click", () => stepLightbox(-1));
  el.querySelector("#lb-btn-next")?.addEventListener("click", () => stepLightbox(1));
  el.querySelector("#lb-btn-zoom")?.addEventListener("click", () => toggleZoom());
  el.querySelector("#lb-img")?.addEventListener("click", () => toggleZoom());

  document.body.appendChild(el);
  modalEl = el;
  bindGlobalKeydown();
  return modalEl;
}

function bindGlobalKeydown() {
  if (keydownBound || typeof document === "undefined") return;
  keydownBound = true;
  document.addEventListener("keydown", (ev) => {
    if (!open) return;
    if (ev.key === "Escape") {
      ev.preventDefault();
      ev.stopPropagation();
      closeLightbox();
      return;
    }
    if (ev.key === "ArrowLeft") {
      ev.preventDefault();
      stepLightbox(-1);
      return;
    }
    if (ev.key === "ArrowRight") {
      ev.preventDefault();
      stepLightbox(1);
      return;
    }
    if ((ev.key === "z" || ev.key === "Z") && !ev.metaKey && !ev.ctrlKey && !ev.altKey) {
      ev.preventDefault();
      toggleZoom();
    }
  });
}

function syncZoomUI() {
  if (!modalEl) return;
  const stage = modalEl.querySelector("#lb-stage");
  const img = modalEl.querySelector("#lb-img");
  const btn = modalEl.querySelector("#lb-btn-zoom");
  stage?.classList.toggle("is-zoomed", zoomed);
  img?.classList.toggle("is-zoomed", zoomed);
  if (btn) {
    btn.textContent = zoomed ? "1× Fit" : "2× Zoom";
    btn.setAttribute("aria-pressed", String(zoomed));
  }
  if (!zoomed && stage) {
    stage.scrollTop = 0;
    stage.scrollLeft = 0;
  }
}

function toggleZoom() {
  zoomed = !zoomed;
  syncZoomUI();
}

function renderActiveItem() {
  if (!modalEl || !galleryItems.length) return;
  const item = galleryItems[activeIndex] || galleryItems[0];
  const img = modalEl.querySelector("#lb-img");
  const titleEl = modalEl.querySelector("#lb-title");
  const counterEl = modalEl.querySelector("#lb-counter");
  const capEl = modalEl.querySelector("#lb-caption");
  const rawLink = modalEl.querySelector("#lb-link-raw");
  const prevBtn = modalEl.querySelector("#lb-btn-prev");
  const nextBtn = modalEl.querySelector("#lb-btn-next");

  zoomed = false;
  syncZoomUI();

  if (img) {
    img.src = item.src || "";
    img.alt = item.alt || "";
  }
  if (titleEl) {
    titleEl.textContent = item.title || item.alt || "Validation Figure";
  }
  const hasMulti = galleryItems.length > 1;
  if (counterEl) {
    counterEl.textContent = hasMulti ? `${activeIndex + 1} of ${galleryItems.length}` : "";
    counterEl.classList.toggle("is-hidden", !hasMulti);
  }
  if (capEl) {
    capEl.textContent = item.caption || "";
    capEl.classList.toggle("is-hidden", !item.caption);
  }
  if (rawLink) {
    rawLink.href = item.src || "#";
  }
  if (prevBtn) {
    prevBtn.classList.toggle("is-hidden", !hasMulti);
  }
  if (nextBtn) {
    nextBtn.classList.toggle("is-hidden", !hasMulti);
  }
}

function stepLightbox(delta) {
  if (!open || galleryItems.length <= 1) return;
  activeIndex = (activeIndex + delta + galleryItems.length) % galleryItems.length;
  renderActiveItem();
}

export function isLightboxOpen() {
  return open;
}

export function openLightbox({ src = "", alt = "", title = "", caption = "", items = null, index = 0 } = {}) {
  const el = ensureModal();
  if (!el) return false;

  if (Array.isArray(items) && items.length > 0) {
    galleryItems = items.map((it) => ({
      src: String(it?.src || ""),
      alt: String(it?.alt || ""),
      title: String(it?.title || it?.alt || ""),
      caption: String(it?.caption || ""),
    }));
    activeIndex = Math.max(0, Math.min(Number(index) || 0, galleryItems.length - 1));
  } else if (src) {
    galleryItems = [{ src: String(src), alt: String(alt || ""), title: String(title || alt || ""), caption: String(caption || "") }];
    activeIndex = 0;
  } else {
    return false;
  }

  lastFocusedEl = document.activeElement instanceof HTMLElement ? document.activeElement : null;
  open = true;
  renderActiveItem();
  el.classList.remove("is-hidden");
  document.body.classList.add("has-lightbox-open");
  el.querySelector("#lb-btn-close")?.focus?.();
  return true;
}

export function closeLightbox() {
  if (!open) return;
  open = false;
  zoomed = false;
  modalEl?.classList.add("is-hidden");
  document.body?.classList?.remove("has-lightbox-open");
  if (lastFocusedEl && typeof lastFocusedEl.focus === "function" && lastFocusedEl.isConnected) {
    lastFocusedEl.focus();
  }
  lastFocusedEl = null;
}

export function bindLightboxGallery(rootEl, selector = "[data-lightbox]") {
  if (!rootEl || typeof rootEl.addEventListener !== "function") return () => {};
  const existing = boundRoots.get(rootEl);
  if (existing) return existing;

  const handler = (ev) => {
    const trigger = ev.target?.closest?.(selector);
    if (!trigger || !rootEl.contains(trigger)) return;
    if (ev.metaKey || ev.ctrlKey || ev.shiftKey || ev.altKey || ev.button === 1) return;

    const allTriggers = Array.from(rootEl.querySelectorAll(selector));
    const items = [];
    let clickedIdx = 0;

    for (const el of allTriggers) {
      const img = el.querySelector("img");
      const src = el.getAttribute("data-lightbox-src") || img?.getAttribute("src") || "";
      if (!src) continue;
      if (el === trigger) clickedIdx = items.length;
      const alt = el.getAttribute("data-lightbox-alt") || img?.getAttribute("alt") || "";
      const title = el.getAttribute("data-lightbox-title") || alt;
      const fig = el.closest("figure");
      const caption =
        el.getAttribute("data-lightbox-caption") ||
        fig?.querySelector("figcaption")?.textContent?.trim() ||
        "";
      items.push({ src, alt, title, caption });
    }

    if (!items.length) return;
    ev.preventDefault();
    openLightbox({ items, index: clickedIdx });
  };

  rootEl.addEventListener("click", handler);
  const cleanup = () => {
    rootEl.removeEventListener("click", handler);
    boundRoots.delete(rootEl);
  };
  boundRoots.set(rootEl, cleanup);
  return cleanup;
}
