// Shared helpers for all pages.
(function () {
  "use strict";

  const csrf = document.querySelector('meta[name="csrf-token"]');

  /** fetch() wrapper that sends the CSRF token and returns parsed JSON. */
  window.sfFetch = async function (url, options = {}) {
    const headers = Object.assign({ "X-CSRFToken": csrf ? csrf.content : "" },
                                  options.headers || {});
    const response = await fetch(url, Object.assign({}, options, {
      headers, credentials: "same-origin"
    }));
    let body = null;
    try { body = await response.json(); } catch (e) { body = null; }
    if (!body) body = { ok: false, error: "Unexpected server response (" + response.status + ")." };
    return body;
  };

  /** Escape text before inserting it into HTML. */
  window.sfEscape = function (text) {
    const div = document.createElement("div");
    div.textContent = text == null ? "" : String(text);
    return div.innerHTML;
  };

  /* Top bar: a soft shadow once the page is scrolled, to separate it from the content. */
  const topbar = document.querySelector(".sf-topbar");
  if (topbar) {
    const onScroll = () => topbar.classList.toggle("sf-scrolled", window.scrollY > 4);
    window.addEventListener("scroll", onScroll, { passive: true });
    onScroll();
  }
})();
