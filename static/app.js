(() => {
  const CLASSES = ["netral", "senang", "sedih"];
  const CLASS_COLORS = {
    netral: "#38bdf8",
    senang: "#22c55e",
    sedih: "#a855f7",
  };
  const CLASS_ICON = {
    netral: "😐",
    senang: "😄",
    sedih: "😢",
  };
  const SOURCE_LABELS = {
    gallery: "Input: Foto Galeri",
    camera: "Input: Foto Kamera Laptop",
    sample: "Input: Sampel Kaggle FER-2013",
    live: "Input: Kamera Live",
  };

  // --- Tab Utama ---
  const tabBtns = document.querySelectorAll(".tab-btn");
  const tabPanels = document.querySelectorAll(".tab-panel");
  tabBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      tabBtns.forEach((b) => b.classList.toggle("active", b === btn));
      tabPanels.forEach((p) => p.classList.toggle("active", p.id === `tab-${target}`));
    });
  });

  // --- Switcher Sumber Input (Galeri vs Kamera) ---
  const sourceBtns = document.querySelectorAll(".source-btn");
  const sourcePanels = document.querySelectorAll(".source-panel");
  sourceBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.source;
      sourceBtns.forEach((b) => b.classList.toggle("active", b === btn));
      sourcePanels.forEach((p) => p.classList.toggle("active", p.id === `source-${target}`));
    });
  });

  // --- Elemen Global ---
  const modelStatusBadge = document.getElementById("model-status-badge");
  const accuracyBadge = document.getElementById("accuracy-badge");

  // --- Elemen Galeri ---
  const galleryForm = document.getElementById("gallery-form");
  const galleryInput = document.getElementById("gallery-input");
  const dropArea = document.getElementById("drop-area");
  const dropTitle = document.getElementById("drop-title");
  const galleryPreviewWrap = document.getElementById("gallery-preview-wrap");
  const galleryPreviewImg = document.getElementById("gallery-preview-img");
  const chkCroppedMode = document.getElementById("chk-cropped-mode");
  const btnClassifyGallery = document.getElementById("btn-classify-gallery");

  // --- Elemen Kamera ---
  const video = document.getElementById("webcam-video");
  const overlay = document.getElementById("webcam-overlay");
  const overlayCtx = overlay.getContext("2d");
  const placeholder = document.getElementById("webcam-placeholder");
  const btnStartCam = document.getElementById("btn-start-cam");
  const btnCapturePhoto = document.getElementById("btn-capture-photo");
  const btnStopCam = document.getElementById("btn-stop-cam");
  const chkMirror = document.getElementById("chk-mirror");
  const chkLiveAuto = document.getElementById("chk-live-auto");
  const camError = document.getElementById("cam-error");

  // --- Elemen Output ---
  const outputSourcePill = document.getElementById("output-source-pill");
  const outputEmpty = document.getElementById("output-empty");
  const outputContent = document.getElementById("output-content");
  const outputError = document.getElementById("output-error");
  const outAnnotated = document.getElementById("out-annotated");
  const faceSelector = document.getElementById("face-selector");
  const outHeroCard = document.getElementById("out-hero-card");
  const outEmoji = document.getElementById("out-emoji");
  const outLabel = document.getElementById("out-label");
  const outConf = document.getElementById("out-conf");
  const outFaceCount = document.getElementById("out-face-count");
  const outMs = document.getElementById("out-ms");
  const outPcaCoords = document.getElementById("out-pca-coords");
  const outRoi = document.getElementById("out-roi");
  const outPreprocessed = document.getElementById("out-preprocessed");
  const outHog = document.getElementById("out-hog");

  // --- Elemen Dataset & Evaluasi ---
  const btnRetrain = document.getElementById("btn-retrain");
  const btnRefreshSamples = document.getElementById("btn-refresh-samples");
  const trainLogBox = document.getElementById("train-log-box");
  const trainStatusText = document.getElementById("train-status-text");
  const trainLogsPre = document.getElementById("train-logs");

  // --- State ---
  let selectedGalleryFile = null;
  let lastResultFaces = [];
  let mediaStream = null;
  let camRunning = false;
  let liveInFlight = false;
  const captureCanvas = document.createElement("canvas");
  const captureCtx = captureCanvas.getContext("2d");

  function showCamError(msg) {
    if (!msg) {
      camError.classList.add("hidden");
      camError.textContent = "";
    } else {
      camError.textContent = msg;
      camError.classList.remove("hidden");
    }
  }

  function showFaceDetail(face) {
    const label = face.label;
    outHeroCard.className = `expression-hero ${label}`;
    outEmoji.textContent = CLASS_ICON[label] || "🙂";
    outLabel.textContent = label.toUpperCase();
    outConf.textContent = `Keyakinan: ${face.confidence.toFixed(1)}%`;

    CLASSES.forEach((cls) => {
      const val = (face.scores && typeof face.scores[cls] === "number") ? face.scores[cls] : 0;
      const scoreEl = document.getElementById(`out-score-${cls}`);
      const barEl = document.getElementById(`out-bar-${cls}`);
      if (scoreEl) scoreEl.textContent = `${val.toFixed(1)}%`;
      if (barEl) barEl.style.width = `${Math.min(100, Math.max(0, val))}%`;
    });

    if (face.pca_2d) {
      outPcaCoords.textContent = `PCA: (${face.pca_2d[0]}, ${face.pca_2d[1]})`;
    }
    if (face.roi_b64) outRoi.src = face.roi_b64;
    if (face.preprocessed_b64) outPreprocessed.src = face.preprocessed_b64;
    if (face.hog_vis_b64) outHog.src = face.hog_vis_b64;
  }

  function renderClassificationOutput(data, sourceOverride) {
    outputError.classList.add("hidden");
    if (data.error) {
      outputError.textContent = data.error;
      outputError.classList.remove("hidden");
      return;
    }

    const srcKey = sourceOverride || data.source || "gallery";
    outputSourcePill.textContent = SOURCE_LABELS[srcKey] || "Input Diproses";
    outputSourcePill.classList.add("on");

    outputEmpty.classList.add("hidden");
    outputContent.classList.remove("hidden");
    outAnnotated.src = data.annotated_b64 || "";
    outMs.textContent = `${data.inference_ms} ms`;

    const faces = data.faces || [];
    lastResultFaces = faces;
    outFaceCount.textContent = String(faces.length);

    if (faces.length === 0) {
      faceSelector.classList.add("hidden");
      outHeroCard.className = "expression-hero";
      outEmoji.textContent = "❓";
      outLabel.textContent = "Wajah Tidak Terdeteksi";
      outConf.textContent = "Coba foto lain atau posisikan wajah menghadap kamera";
      CLASSES.forEach((cls) => {
        const scoreEl = document.getElementById(`out-score-${cls}`);
        const barEl = document.getElementById(`out-bar-${cls}`);
        if (scoreEl) scoreEl.textContent = "0%";
        if (barEl) barEl.style.width = "0%";
      });
      outPcaCoords.textContent = "PCA: (-, -)";
      outRoi.removeAttribute("src");
      outPreprocessed.removeAttribute("src");
      outHog.removeAttribute("src");
      outputError.textContent =
        "Haar Cascade tidak menemukan wajah pada foto. Jika foto sudah berupa potongan wajah (mis. 48x48), centang opsi 'Foto sudah berupa crop wajah'.";
      outputError.classList.remove("hidden");
      return;
    }

    if (faces.length > 1) {
      faceSelector.classList.remove("hidden");
      faceSelector.innerHTML = "";
      faces.forEach((face, idx) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = `face-pill${idx === 0 ? " active" : ""}`;
        btn.textContent = `Wajah #${face.face_index}: ${face.label.toUpperCase()} (${face.confidence}%)`;
        btn.addEventListener("click", () => {
          faceSelector.querySelectorAll(".face-pill").forEach((p, i) => p.classList.toggle("active", i === idx));
          showFaceDetail(lastResultFaces[idx]);
        });
        faceSelector.appendChild(btn);
      });
    } else {
      faceSelector.classList.add("hidden");
    }

    showFaceDetail(faces[0]);
  }

  // --- Galeri Upload ---
  function handleGalleryFile(file) {
    if (!file) return;
    selectedGalleryFile = file;
    dropTitle.textContent = `Foto dipilih: ${file.name}`;
    btnClassifyGallery.disabled = false;

    const reader = new FileReader();
    reader.onload = (ev) => {
      galleryPreviewImg.src = ev.target.result;
      galleryPreviewWrap.classList.remove("hidden");
    };
    reader.readAsDataURL(file);
  }

  galleryInput.addEventListener("change", (e) => handleGalleryFile(e.target.files[0]));
  dropArea.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropArea.classList.add("dragover");
  });
  dropArea.addEventListener("dragleave", () => dropArea.classList.remove("dragover"));
  dropArea.addEventListener("drop", (e) => {
    e.preventDefault();
    dropArea.classList.remove("dragover");
    if (e.dataTransfer.files.length > 0) {
      handleGalleryFile(e.dataTransfer.files[0]);
    }
  });

  galleryForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!selectedGalleryFile) return;

    const formData = new FormData();
    formData.append("image", selectedGalleryFile);
    formData.append("cropped_face", chkCroppedMode.checked ? "true" : "false");
    formData.append("source", "gallery");

    btnClassifyGallery.disabled = true;
    btnClassifyGallery.textContent = "Mendeteksi & Mengklasifikasi...";
    try {
      const res = await fetch("/api/predict_image", { method: "POST", body: formData });
      const data = await res.json();
      renderClassificationOutput(data, "gallery");
    } catch (err) {
      renderClassificationOutput({ error: "Gagal mengirim foto ke server lokal." });
    } finally {
      btnClassifyGallery.disabled = false;
      btnClassifyGallery.textContent = "Deteksi & Klasifikasi Ekspresi";
    }
  });

  // --- Kamera Laptop ---
  function updateMirrorClass() {
    video.classList.toggle("mirrored", chkMirror.checked);
  }
  chkMirror.addEventListener("change", updateMirrorClass);
  updateMirrorClass();

  function captureVideoDataUrl(maxWidth = 640) {
    const scale = video.videoWidth > maxWidth ? maxWidth / video.videoWidth : 1;
    const w = Math.round(video.videoWidth * scale);
    const h = Math.round(video.videoHeight * scale);
    captureCanvas.width = w;
    captureCanvas.height = h;
    captureCtx.save();
    if (chkMirror.checked) {
      captureCtx.translate(w, 0);
      captureCtx.scale(-1, 1);
    }
    captureCtx.drawImage(video, 0, 0, w, h);
    captureCtx.restore();
    return { dataUrl: captureCanvas.toDataURL("image/jpeg", 0.88), w, h };
  }

  function drawLiveOverlay(faces, frameW, frameH) {
    if (overlay.width !== frameW || overlay.height !== frameH) {
      overlay.width = frameW;
      overlay.height = frameH;
    }
    overlayCtx.clearRect(0, 0, frameW, frameH);
    faces.forEach((face) => {
      const [x, y, w, h] = face.box;
      const color = CLASS_COLORS[face.label] || "#ffffff";
      overlayCtx.strokeStyle = color;
      overlayCtx.lineWidth = 3;
      overlayCtx.strokeRect(x, y, w, h);

      const text = `${face.label.toUpperCase()} (${face.confidence.toFixed(1)}%)`;
      overlayCtx.font = "bold 16px Segoe UI, sans-serif";
      const tw = overlayCtx.measureText(text).width;
      const by = Math.max(24, y - 8);
      overlayCtx.fillStyle = color;
      overlayCtx.fillRect(x, by - 22, tw + 14, 24);
      overlayCtx.fillStyle = "#ffffff";
      overlayCtx.fillText(text, x + 7, by - 5);
    });
  }

  async function runLiveTick() {
    if (!camRunning || !chkLiveAuto.checked) {
      overlayCtx.clearRect(0, 0, overlay.width, overlay.height);
      return;
    }
    if (!liveInFlight && video.readyState >= 2 && video.videoWidth > 0) {
      liveInFlight = true;
      const { dataUrl, w, h } = captureVideoDataUrl(480);
      try {
        const res = await fetch("/api/predict_image", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ image: dataUrl, source: "live", cropped_face: false }),
        });
        const data = await res.json();
        if (res.ok) {
          showCamError("");
          drawLiveOverlay(data.faces || [], w, h);
          if (data.faces && data.faces.length > 0) {
            renderClassificationOutput(data, "live");
          }
        } else {
          showCamError(data.error || "Gagal memproses frame kamera.");
        }
      } catch (err) {
        showCamError(`Terjadi kesalahan saat memproses frame: ${err.message}`);
      } finally {
        liveInFlight = false;
      }
    }
    if (camRunning && chkLiveAuto.checked) {
      setTimeout(() => requestAnimationFrame(runLiveTick), 120);
    }
  }

  chkLiveAuto.addEventListener("change", () => {
    if (chkLiveAuto.checked && camRunning) {
      runLiveTick();
    } else {
      overlayCtx.clearRect(0, 0, overlay.width, overlay.height);
    }
  });

  btnStartCam.addEventListener("click", async () => {
    showCamError("");
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showCamError("Browser tidak mendukung akses kamera. Gunakan Chrome atau Edge terbaru.");
      return;
    }
    try {
      mediaStream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
        audio: false,
      });
      video.srcObject = mediaStream;
      await video.play();

      camRunning = true;
      placeholder.classList.add("hidden");
      btnStartCam.disabled = true;
      btnCapturePhoto.disabled = false;
      btnStopCam.disabled = false;
      if (chkLiveAuto.checked) runLiveTick();
    } catch (err) {
      showCamError(`Gagal membuka kamera laptop: ${err.message}. Pastikan izin kamera diizinkan.`);
    }
  });

  btnCapturePhoto.addEventListener("click", async () => {
    if (!camRunning || video.readyState < 2) return;
    showCamError("");
    btnCapturePhoto.disabled = true;
    btnCapturePhoto.textContent = "Memproses Foto...";

    const { dataUrl } = captureVideoDataUrl(720);
    try {
      const res = await fetch("/api/predict_image", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image: dataUrl, source: "camera", cropped_face: false }),
      });
      const data = await res.json();
      renderClassificationOutput(data, "camera");
    } catch (err) {
      renderClassificationOutput({ error: "Gagal memproses foto dari kamera." });
    } finally {
      btnCapturePhoto.disabled = false;
      btnCapturePhoto.textContent = "Jepret Foto & Klasifikasi";
    }
  });

  btnStopCam.addEventListener("click", () => {
    camRunning = false;
    if (mediaStream) {
      mediaStream.getTracks().forEach((t) => t.stop());
      mediaStream = null;
    }
    video.srcObject = null;
    overlayCtx.clearRect(0, 0, overlay.width, overlay.height);
    placeholder.classList.remove("hidden");
    btnStartCam.disabled = false;
    btnCapturePhoto.disabled = true;
    btnStopCam.disabled = true;
  });

  // --- Uji Cepat Sampel Dataset Kaggle ---
  async function analyzeDatasetSample(relPath) {
    try {
      const res = await fetch("/api/predict_image", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sample_path: relPath, cropped_face: true, source: "sample" }),
      });
      const data = await res.json();
      renderClassificationOutput(data, "sample");
    } catch (err) {
      renderClassificationOutput({ error: "Gagal menganalisis sampel dataset." });
    }
  }

  async function loadDatasetSamples() {
    const container = document.getElementById("quick-sample-grid");
    try {
      const res = await fetch("/api/dataset_samples");
      const data = await res.json();
      container.innerHTML = "";
      CLASSES.forEach((cls) => {
        const list = data.samples[cls] || [];
        const wrap = document.createElement("div");
        const title = document.createElement("div");
        title.className = "sample-group-title";
        title.style.color = CLASS_COLORS[cls];
        title.textContent = `${cls} (Klik untuk uji)`;
        wrap.appendChild(title);

        const row = document.createElement("div");
        row.className = "sample-row";
        list.forEach((item) => {
          const img = document.createElement("img");
          img.src = item.url;
          img.alt = `${cls} sample`;
          img.className = "sample-thumb";
          img.title = `Uji sampel ${cls}: ${item.name}`;
          img.addEventListener("click", () => analyzeDatasetSample(item.rel_path));
          row.appendChild(img);
        });
        wrap.appendChild(row);
        container.appendChild(wrap);
      });
    } catch (err) {
      container.innerHTML = `<p class="muted">Gagal memuat sampel dataset.</p>`;
    }
  }
  btnRefreshSamples.addEventListener("click", loadDatasetSamples);

  // --- Status & Evaluasi ---
  function renderStatusAndMetrics(data) {
    if (data.model_loaded) {
      modelStatusBadge.textContent = "Model Siap (HOG + PCA)";
      modelStatusBadge.classList.remove("warn");
    } else {
      modelStatusBadge.textContent = "Model Belum Dilatih";
      modelStatusBadge.classList.add("warn");
    }

    const m = data.metrics;
    if (m) {
      const totalTrain = Number(m.train_samples || 0);
      const totalTest = Number(m.test_samples || 0);
      const totalDataset = totalTrain + totalTest;
      const testPct = totalDataset > 0 ? ((totalTest / totalDataset) * 100).toFixed(1) : "0.0";

      accuracyBadge.textContent = `Akurasi Uji: ${m.accuracy}%`;
      document.getElementById("ds-total").textContent = `${totalDataset.toLocaleString("id-ID")} Gambar`;
      document.getElementById("ds-source").textContent = `${m.dataset_source || "Kaggle FER-2013"} • ${CLASSES.length} kelas`;
      document.getElementById("ds-train-total").textContent = `${totalTrain.toLocaleString("id-ID")} Gambar`;
      document.getElementById("ds-train-aug").textContent =
        `${(m.train_samples_augmented || totalTrain).toLocaleString("id-ID")} sampel (augmentasi flip)`;
      document.getElementById("ds-test-total").textContent = `${totalTest.toLocaleString("id-ID")} Gambar`;
      document.getElementById("ds-test-ratio").textContent = `${testPct}% dari total dataset`;
      document.getElementById("eval-acc").textContent = `${m.accuracy}%`;
      document.getElementById("eval-f1").textContent = `Macro F1: ${m.macro_f1}%`;
      document.getElementById("eval-hog-dim").textContent = `${m.hog_dimensions.toLocaleString("id-ID")} Fitur`;
      document.getElementById("eval-pca-dim").textContent = `${m.pca_components} Komponen`;
      document.getElementById("eval-pca-var").textContent = `Variansi: ${m.pca_explained_variance_pct}%`;

      const tbody = document.getElementById("class-metrics-body");
      const tfoot = document.getElementById("class-metrics-foot");
      tbody.innerHTML = "";
      let sumPrec = 0;
      let sumRec = 0;
      let sumF1 = 0;

      CLASSES.forEach((cls) => {
        const cm = m.per_class[cls];
        const trCnt = m.train_counts[cls] || 0;
        const teCnt = m.test_counts[cls] || 0;
        sumPrec += cm.precision;
        sumRec += cm.recall;
        sumF1 += cm.f1;

        const tr = document.createElement("tr");
        tr.innerHTML = `
          <td><strong style="color:${CLASS_COLORS[cls]}">${cls.toUpperCase()}</strong></td>
          <td>${trCnt.toLocaleString("id-ID")}</td>
          <td>${teCnt.toLocaleString("id-ID")}</td>
          <td><strong>${(trCnt + teCnt).toLocaleString("id-ID")}</strong></td>
          <td>${cm.precision}%</td>
          <td>${cm.recall}%</td>
          <td><strong>${cm.f1}%</strong></td>
        `;
        tbody.appendChild(tr);
      });

      const nCls = CLASSES.length || 1;
      tfoot.innerHTML = `
        <tr>
          <td>TOTAL / RATA-RATA</td>
          <td>${totalTrain.toLocaleString("id-ID")}</td>
          <td>${totalTest.toLocaleString("id-ID")}</td>
          <td>${totalDataset.toLocaleString("id-ID")}</td>
          <td>${(sumPrec / nCls).toFixed(2)}%</td>
          <td>${(sumRec / nCls).toFixed(2)}%</td>
          <td>${(sumF1 / nCls).toFixed(2)}%</td>
        </tr>
      `;
    }

    const ts = Date.now();
    if (data.plots) {
      if (data.plots["confusion_matrix.png"]) {
        document.getElementById("plot-cm").src = `/models/confusion_matrix.png?t=${ts}`;
      }
      if (data.plots["pca_projection_2d.png"]) {
        document.getElementById("plot-pca-2d").src = `/models/pca_projection_2d.png?t=${ts}`;
      }
      if (data.plots["pca_explained_variance.png"]) {
        document.getElementById("plot-pca-var").src = `/models/pca_explained_variance.png?t=${ts}`;
      }
    }
  }

  async function refreshStatus() {
    try {
      const res = await fetch("/api/status");
      const data = await res.json();
      renderStatusAndMetrics(data);
    } catch (err) {
      modelStatusBadge.textContent = "Server Offline";
      modelStatusBadge.classList.add("warn");
    }
  }

  // --- Retrain ---
  let trainPoller = null;
  async function pollTraining() {
    try {
      const res = await fetch("/api/train_status");
      const data = await res.json();
      const tr = data.training;
      trainLogBox.classList.remove("hidden");
      trainLogsPre.textContent = (tr.logs || []).join("\n");
      trainLogsPre.scrollTop = trainLogsPre.scrollHeight;

      if (tr.status === "running") {
        trainStatusText.textContent = "Sedang melatih...";
      } else if (tr.status === "done") {
        trainStatusText.textContent = "Selesai";
        btnRetrain.disabled = false;
        clearInterval(trainPoller);
        trainPoller = null;
        await refreshStatus();
      } else if (tr.status === "error") {
        trainStatusText.textContent = `Gagal: ${tr.error}`;
        btnRetrain.disabled = false;
        clearInterval(trainPoller);
        trainPoller = null;
      }
    } catch (err) {
      clearInterval(trainPoller);
      trainPoller = null;
      btnRetrain.disabled = false;
    }
  }

  btnRetrain.addEventListener("click", async () => {
    btnRetrain.disabled = true;
    trainLogBox.classList.remove("hidden");
    trainStatusText.textContent = "Memulai...";
    trainLogsPre.textContent = "Mengirim permintaan pelatihan model...";
    try {
      await fetch("/api/train", { method: "POST" });
      if (!trainPoller) {
        trainPoller = setInterval(pollTraining, 1200);
      }
    } catch (err) {
      trainStatusText.textContent = "Gagal memulai pelatihan.";
      btnRetrain.disabled = false;
    }
  });

  // Init
  refreshStatus();
  loadDatasetSamples();
})();
