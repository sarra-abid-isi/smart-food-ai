// Add-food page: food recognition + OCR date reading, both editable by the user.
(function () {
  "use strict";
  const T = window.SF_TEXT;
  const $ = (id) => document.getElementById(id);
  const esc = window.sfEscape;

  // ------------------------------------------------------------------ helpers
  function preview(input, img, button, picker) {
    input.addEventListener("change", () => {
      const file = input.files[0];
      button.disabled = !file;
      picker.classList.toggle("has-image", !!file);
      if (!file) { img.classList.add("d-none"); return; }
      img.src = URL.createObjectURL(file);
      img.classList.remove("d-none");
    });
  }

  /**
   * Phone photos are large (often 3-5 MB, HEIC on iPhone). Re-draw them on a
   * canvas and send a JPEG of at most `maxSide` pixels: faster upload over Wi-Fi,
   * always a format the server accepts, and the browser applies the photo's
   * rotation. If anything fails, the original file is sent instead.
   */
  async function shrink(file, maxSide) {
    try {
      const url = URL.createObjectURL(file);
      const img = await new Promise((resolve, reject) => {
        const i = new Image();
        i.onload = () => resolve(i);
        i.onerror = reject;
        i.src = url;
      });
      const scale = Math.min(1, maxSide / Math.max(img.naturalWidth, img.naturalHeight));
      const canvas = document.createElement("canvas");
      canvas.width = Math.round(img.naturalWidth * scale);
      canvas.height = Math.round(img.naturalHeight * scale);
      const ctx = canvas.getContext("2d");
      ctx.fillStyle = "#fff";                         // transparent PNG -> white
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
      URL.revokeObjectURL(url);
      const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.88));
      return blob ? new File([blob], "photo.jpg", { type: "image/jpeg" }) : file;
    } catch (e) {
      return file;
    }
  }

  function busy(button, on) {
    if (on) {
      button.dataset.label = button.innerHTML;
      button.innerHTML = '<span class="spinner-border spinner-border-sm"></span> ' + esc(T.working);
      button.disabled = true;
    } else {
      button.innerHTML = button.dataset.label;
      button.disabled = false;
    }
  }

  function flash(el) {
    el.classList.remove("sf-flash");
    void el.offsetWidth;          // restart the animation
    el.classList.add("sf-flash");
  }

  function setField(id, value) {
    const el = $(id);
    if (!el || value == null) return;
    el.value = value;
    flash(el);
  }

  function alertBox(type, html) {
    return '<div class="alert alert-' + type + ' small mb-2" role="alert">' + html + "</div>";
  }

  function capitalise(s) { return s ? s.charAt(0).toUpperCase() + s.slice(1) : s; }

  // ------------------------------------------------------- 1. recognition
  preview($("food_image"), $("food_preview"), $("btn_predict"), $("food_picker"));

  $("btn_predict").addEventListener("click", async () => {
    const out = $("predict_result");
    const button = $("btn_predict");
    busy(button, true);
    out.innerHTML = "";
    try {
      const data = new FormData();
      data.append("image", await shrink($("food_image").files[0], 1600));
      const res = await window.sfFetch("/api/recognition/predict", { method: "POST", body: data });
      if (!res.ok) { out.innerHTML = alertBox("danger", esc(res.error)); return; }
      const d = res.data;
      $("upload_token").value = d.upload_token || "";
      if (!d.available) { out.innerHTML = alertBox("secondary", esc(d.message)); return; }
      $("recognition_log_id").value = d.recognition_log_id || "";

      let html = alertBox(d.uncertain ? "warning" : "info", esc(d.message));
      html += '<p class="small fw-semibold mb-1">' + esc(T.topPredictions) + "</p>";
      html += '<div class="d-grid gap-1">';
      d.predictions.forEach((p, i) => {
        const pct = Math.round(p.score * 100);
        html += '<button type="button" class="btn btn-sm btn-outline-secondary sf-pred-btn" ' +
                'data-label="' + esc(p.label) + '" data-category="' + esc(p.suggested_category) + '">' +
                '<span class="fw-semibold">' + esc(capitalise(p.label)) + "</span>" +
                ' <span class="text-muted">· ' + esc(T.score) + " " + pct + "%</span>" +
                '<div class="progress mt-1" style="height:4px"><div class="progress-bar bg-success" style="width:' + pct + '%"></div></div>' +
                "</button>";
      });
      html += "</div><p class='small text-muted mt-2 mb-0'>" + esc(T.scoreNote) + "</p>";
      out.innerHTML = html;

      out.querySelectorAll(".sf-pred-btn").forEach((b) => b.addEventListener("click", () => {
        setField("name", capitalise(b.dataset.label));
        setField("category", b.dataset.category);
      }));
      // Pre-fill only when the model is confident enough; the user can still change it.
      if (!d.uncertain && !$("name").value) {
        setField("name", capitalise(d.predictions[0].label));
        setField("category", d.predictions[0].suggested_category);
      }
    } catch (e) {
      out.innerHTML = alertBox("danger", esc(T.networkError));
    } finally {
      busy(button, false);
    }
  });

  // --------------------------------------------------------------- 2. OCR
  preview($("label_image"), $("label_preview"), $("btn_ocr"), $("label_picker"));

  function useDate(iso, type) {
    setField("date_value", iso);
    if (type === "use_by" || type === "best_before") setField("date_type", type);
    $("confirm_box").classList.remove("d-none");
    $("ocr_date_confirmed").checked = false;     // the user must tick it explicitly
    flash($("confirm_box"));
  }

  $("btn_ocr").addEventListener("click", async () => {
    const out = $("ocr_result");
    const button = $("btn_ocr");
    busy(button, true);
    out.innerHTML = "";
    try {
      const data = new FormData();
      // keep more pixels for the label: small printed digits need them
      data.append("image", await shrink($("label_image").files[0], 2000));
      const res = await window.sfFetch("/api/ocr/scan-date", { method: "POST", body: data });
      if (!res.ok) { out.innerHTML = alertBox("danger", esc(res.error)); return; }
      const d = res.data;
      $("ocr_log_id").value = d.ocr_log_id || "";
      $("confirm_box").classList.remove("d-none");

      let html = '<p class="small fw-semibold mb-1">' + esc(T.ocrText) + "</p>" +
                 '<div class="sf-raw-box mb-2"><code class="sf-raw">' +
                 esc(d.raw_text || T.noText) + "</code></div>";

      if (!d.candidates.length) {
        html += alertBox("secondary", esc(T.noDate));
      } else {
        html += '<p class="small fw-semibold mb-1">' + esc(T.candidates) + "</p><div class='d-grid gap-2'>";
        d.candidates.forEach((c) => {
          const typeLabel = T.types[c.date_type] || c.date_type;
          html += '<div class="sf-candidate small">' +
                  "<div><code>" + esc(c.text) + "</code> · <em>" + esc(typeLabel) + "</em></div>";
          if (c.note) html += '<div class="text-muted">' + esc(c.note) + "</div>";
          if (c.status === "ambiguous") html += '<div class="text-warning-emphasis">' + esc(T.ambiguous) + "</div>";
          if (c.alternatives.length) {
            html += '<div class="d-flex flex-wrap gap-1 mt-1">';
            c.alternatives.forEach((iso) => {
              html += '<button type="button" class="btn btn-sm btn-outline-success sf-use-date" ' +
                      'data-date="' + esc(iso) + '" data-type="' + esc(c.date_type) + '">' +
                      esc(T.use) + " " + esc(iso) + "</button>";
            });
            html += "</div>";
          }
          html += "</div>";
        });
        html += "</div>";
        if (d.candidates.some((c) => c.date_type === "unknown")) {
          html += '<p class="small text-muted mt-2 mb-0">' + esc(T.checkType) + "</p>";
        }
      }
      out.innerHTML = html;
      out.querySelectorAll(".sf-use-date").forEach((b) =>
        b.addEventListener("click", () => useDate(b.dataset.date, b.dataset.type)));

      // A single, clear candidate is pre-filled, but still requires the checkbox.
      if (d.suggested_index !== null && d.suggested_index !== undefined) {
        const c = d.candidates[d.suggested_index];
        useDate(c.date, c.date_type);
      }
    } catch (e) {
      out.innerHTML = alertBox("danger", esc(T.networkError));
    } finally {
      busy(button, false);
    }
  });
})();
