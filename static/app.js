(() => {
  const CLASSES = ["netral", "senang", "sedih"];
  const CLASS_COLORS = {
    netral: "#38bdf8",
    senang: "#22c55e",
    sedih: "#a855f7",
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

  async function prepareGalleryBlob(file, isCropped) {
    if (isCropped && file.size <= 1_500_000) {
      return file;
    }
    return new Promise((resolve) => {
      const url = URL.createObjectURL(file);
      const img = new Image();
      img.onload = () => {
        URL.revokeObjectURL(url);
        const maxSide = 960;
        const longest = Math.max(img.width, img.height);
        if (longest <= maxSide && file.size <= 1_500_000) {
          resolve(file);
          return;
        }
        const scale = longest > maxSide ? maxSide / longest : 1;
        const w = Math.max(1, Math.round(img.width * scale));
        const h = Math.max(1, Math.round(img.height * scale));
        const c = document.createElement("canvas");
        c.width = w;
        c.height = h;
        c.getContext("2d").drawImage(img, 0, 0, w, h);
        c.toBlob(
          (blob) => resolve(blob || file),
          "image/jpeg",
          0.88
        );
      };
      img.onerror = () => {
        URL.revokeObjectURL(url);
        resolve(file);
      };
      img.src = url;
    });
  }

  galleryForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!selectedGalleryFile) return;

    btnClassifyGallery.disabled = true;
    btnClassifyGallery.textContent = "Mendeteksi & Mengklasifikasi...";
    try {
      const uploadBlob = await prepareGalleryBlob(selectedGalleryFile, chkCroppedMode.checked);
      const formData = new FormData();
      formData.append("image", uploadBlob, selectedGalleryFile.name || "photo.jpg");
      formData.append("cropped_face", chkCroppedMode.checked ? "true" : "false");
      formData.append("source", "gallery");

      const res = await fetch("/api/predict_image", { method: "POST", body: formData });
      const data = await res.json();
      renderClassificationOutput(data, "gallery");
    } catch (err) {
      renderClassificationOutput({ error: "Gagal mengirim foto ke server." });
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

  // --- Status & Evaluasi ---
  function renderStatusAndMetrics(data) {
    if (data.can_train === false) {
      btnRetrain.disabled = true;
      btnRetrain.textContent = "Latih Ulang (Khusus Lokal)";
      btnRetrain.title = "Pelatihan model hanya dijalankan secara lokal (Vercel bersifat serverless read-only).";
    } else {
      btnRetrain.disabled = false;
      btnRetrain.textContent = "Latih Ulang Model";
      btnRetrain.title = "";
    }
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

      const fInfo = data.feature_info || {};
      const hogInfo = fInfo.hog || {
        image_pixels: 2304,
        full_8x8: 900,
        full_6x6: 1764,
        mouth: 324,
        brow: 360,
        total: m.hog_dimensions || 3348,
      };
      const hogTotal = Number(m.hog_dimensions || hogInfo.total || 3348);

      const skipMatch = String(m.pca_method || "").match(/skip=(\d+)/);
      const kMatch = String(m.pca_method || "").match(/k=(\d+)/);
      const wpMatch = String(m.pca_method || "").match(/wp=([0-9.]+)/);
      const pcaInfo = fInfo.pca || {
        total_components: Number(m.pca_components || 250),
        skip_top_pcs: skipMatch ? Number(skipMatch[1]) : 0,
        active_features: Number(m.pca_components || 250) - (skipMatch ? Number(skipMatch[1]) : 0),
        whiten_power: wpMatch ? Number(wpMatch[1]) : 0.4,
        n_neighbors: kMatch ? Number(kMatch[1]) : 15,
        metric: "cosine",
        class_balance_alpha: 0.5,
        train_vectors: Number(m.train_samples_augmented || m.train_samples || 34020),
      };
      const reductionPct = (
        pcaInfo.reduction_pct != null
          ? Number(pcaInfo.reduction_pct)
          : (1 - pcaInfo.active_features / Math.max(hogTotal, 1)) * 100
      ).toFixed(2);

      document.getElementById("eval-hog-dim").textContent = `${hogTotal.toLocaleString("id-ID")} Fitur`;
      document.getElementById("eval-hog-detail").textContent =
        `${hogInfo.full_8x8} (8×8) + ${hogInfo.full_6x6.toLocaleString("id-ID")} (6×6) + ${hogInfo.mouth} mulut + ${hogInfo.brow} alis`;
      document.getElementById("eval-pca-dim").textContent = `${pcaInfo.active_features} Fitur Aktif`;
      document.getElementById("eval-pca-var").textContent =
        `${pcaInfo.total_components} PC (skip ${pcaInfo.skip_top_pcs} awal) • Variansi ${m.pca_explained_variance_pct}%`;

      document.getElementById("fp-hog-dim").textContent = `${hogTotal.toLocaleString("id-ID")} Fitur`;
      document.getElementById("fp-hog-sub").textContent =
        `Wajah 8×8 (${hogInfo.full_8x8}) + 6×6 (${hogInfo.full_6x6.toLocaleString("id-ID")}) + Mulut (${hogInfo.mouth}) + Alis (${hogInfo.brow})`;
      document.getElementById("fp-pca-total").textContent = `${pcaInfo.total_components} Komponen`;
      document.getElementById("fp-pca-var").textContent =
        `Menyimpan ${m.pca_explained_variance_pct}% variansi informasi HOG`;
      document.getElementById("fp-pca-active").textContent = `${pcaInfo.active_features} Fitur PCA`;
      document.getElementById("fp-pca-sub").textContent =
        `Skip ${pcaInfo.skip_top_pcs} PC awal • Reduksi ${reductionPct}% • k-NN (k=${pcaInfo.n_neighbors})`;

      // Tabel rincian HOG
      const hogRows = [
        {
          part: "Wajah Penuh (Kasar)",
          params: "48×48 px • cell 8×8 • block 16×16 • stride 8×8 • 9 bin",
          formula: "5×5 blok × 4 sel × 9",
          weight: "1.0×",
          count: hogInfo.full_8x8,
        },
        {
          part: "Wajah Penuh (Halus)",
          params: "48×48 px • cell 6×6 • block 12×12 • stride 6×6 • 9 bin",
          formula: "7×7 blok × 4 sel × 9",
          weight: "1.0×",
          count: hogInfo.full_6x6,
        },
        {
          part: "Area Mulut (y:24–46, x:8–40)",
          params: "32×24 px • cell 8×6 • block 16×12 • stride 8×6 • 9 bin",
          formula: "3×3 blok × 4 sel × 9",
          weight: "1.4×",
          count: hogInfo.mouth,
        },
        {
          part: "Area Alis & Mata (y:8–26, x:6–42)",
          params: "36×18 px • cell 6×6 • block 12×12 • stride 6×6 • 9 bin",
          formula: "5×2 blok × 4 sel × 9",
          weight: "1.4×",
          count: hogInfo.brow,
        },
      ];
      document.getElementById("hog-detail-body").innerHTML = hogRows
        .map(
          (r) => `
          <tr>
            <td><strong>${r.part}</strong></td>
            <td class="muted">${r.params}</td>
            <td>${r.formula}</td>
            <td>${r.weight}</td>
            <td><strong>${Number(r.count).toLocaleString("id-ID")}</strong></td>
          </tr>
        `
        )
        .join("");
      document.getElementById("hog-detail-foot").innerHTML = `
        <tr>
          <td colspan="4">TOTAL VEKTOR FITUR HOG (GABUNGAN)</td>
          <td>${hogTotal.toLocaleString("id-ID")} fitur</td>
        </tr>
      `;

      // Tabel rincian PCA
      const trainVecs = Number(pcaInfo.train_vectors || m.train_samples_augmented || m.train_samples || 0);
      const pcaRows = [
        ["Input dari HOG", `${hogTotal.toLocaleString("id-ID")} fitur distandardisasi (StandardScaler: μ=0, σ=1)`],
        ["Komponen Utama PCA", `${pcaInfo.total_components} komponen (solver covariance_eigh) → ${m.pca_explained_variance_pct}% variansi`],
        ["Skip PC Pencahayaan", `Melewati ${pcaInfo.skip_top_pcs} komponen awal (PC1–PC${pcaInfo.skip_top_pcs}) untuk pencahayaan & rambut`],
        ["Fitur PCA Aktif", `<strong>${pcaInfo.active_features} fitur</strong> (PC${pcaInfo.skip_top_pcs + 1}–PC${pcaInfo.total_components}) • Reduksi dimensi ${reductionPct}%`],
        ["Normalisasi Subspace", `Power-whitening (λ<sup>−${pcaInfo.whiten_power ?? 0.4}</sup>) + normalisasi vektor unit L2`],
        ["Klasifikasi Ruang PCA", `Cosine k-NN berbobot jarak (k=${pcaInfo.n_neighbors}, α=${pcaInfo.class_balance_alpha ?? 0.5}) atas ${trainVecs.toLocaleString("id-ID")} vektor latih`],
      ];
      document.getElementById("pca-detail-body").innerHTML = pcaRows
        .map(
          ([k, v]) => `
          <tr>
            <td><strong>${k}</strong></td>
            <td>${v}</td>
          </tr>
        `
        )
        .join("");

      // --- Tabel Perbandingan Lengkap + Daftar Fitur Individual ---
      setupComparisonsAndFeatureList(m, hogInfo, pcaInfo, hogTotal);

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

  // --- Perbandingan Model (Test Set) & Daftar Fitur Individual ---
  let _cachedHogAll = null;
  function getAllHogRows() {
    if (_cachedHogAll) return _cachedHogAll;
    const rows = [];
    const specs = [
      { jenis: "HOG Full 8×8", prefix: "hog_full8", label: "HOG Full 8×8", bx: 5, by: 5 },
      { jenis: "HOG Full 6×6", prefix: "hog_full6", label: "HOG Full 6×6", bx: 7, by: 7 },
      { jenis: "HOG Mulut", prefix: "hog_mouth", label: "HOG Mulut (w=1.4)", bx: 3, by: 3 },
      { jenis: "HOG Alis", prefix: "hog_brow", label: "HOG Alis & Mata (w=1.4)", bx: 5, by: 2 },
    ];
    const angles = [0, 20, 40, 60, 80, 100, 120, 140, 160];
    specs.forEach((sp) => {
      for (let y = 0; y < sp.by; y++) {
        for (let x = 0; x < sp.bx; x++) {
          for (let cy = 0; cy < 2; cy++) {
            for (let cx = 0; cx < 2; cx++) {
              for (let a = 0; a < angles.length; a++) {
                const deg = angles[a];
                rows.push({
                  name: `${sp.label} · Blok (${x},${y}) · Sel (${cx},${cy}) · ${deg}°`,
                  jenis: sp.jenis,
                  code: `${sp.prefix}_b${x}_${y}_c${cx}_${cy}_o${deg}`,
                });
              }
            }
          }
        }
      }
    });
    _cachedHogAll = rows;
    return rows;
  }

  function getModelFeatureRows(comp, pcaInfo, varianceRatios) {
    const scope = comp.feature_scope || "pca_active";
    if (scope === "hog_8x8") {
      return getAllHogRows().slice(0, 900);
    }
    if (scope === "hog_all") {
      return getAllHogRows();
    }
    if (scope === "pca_40") {
      const rows = [];
      for (let i = 1; i <= 40; i++) {
        const pad = String(i).padStart(2, "0");
        rows.push({
          name: `PCA Subspace Kelas · Komponen Utama #${i}`,
          jenis: "PCA Subspace",
          code: `pca_sub_pc_${pad}`,
        });
      }
      return rows;
    }
    if (scope === "pca_200") {
      const rows = [];
      for (let i = 1; i <= 200; i++) {
        const pad = String(i).padStart(3, "0");
        const varPct = varianceRatios[i - 1] != null ? ` (${Number(varianceRatios[i - 1]).toFixed(3)}% var)` : "";
        rows.push({
          name: `PCA Standar · Komponen Utama #${i}${varPct}`,
          jenis: "PCA",
          code: `pca_pc_${pad}`,
        });
      }
      return rows;
    }
    // Default: pca_active (PC6..PC250)
    const startPc = Number(pcaInfo.skip_top_pcs || 5) + 1;
    const totalPc = Number(pcaInfo.total_components || 250);
    const rows = [];
    for (let pc = startPc; pc <= totalPc; pc++) {
      const pad = String(pc).padStart(3, "0");
      const varPct = varianceRatios[pc - 1] != null ? `${Number(varianceRatios[pc - 1]).toFixed(3)}% var` : "";
      const infoStr = varPct ? ` (${varPct} · λ^-${pcaInfo.whiten_power ?? 0.4})` : "";
      rows.push({
        name: `PCA · Komponen Utama #${pc}${infoStr}`,
        jenis: "PCA Aktif",
        code: `pca_pc_${pad}`,
      });
    }
    return rows;
  }

  function setupComparisonsAndFeatureList(m, hogInfo, pcaInfo, hogTotal) {
    const comparisons = (m.comparisons && m.comparisons.length > 0)
      ? m.comparisons
      : [
          {
            id: "pca_whitened_knn",
            model: "PCA + Power-Whitened k-NN",
            features: "HOG Multi-Scale + Regional",
            selection: `PCA (${pcaInfo.total_components} PC, skip ${pcaInfo.skip_top_pcs}, wp=${pcaInfo.whiten_power ?? 0.4})`,
            num_features: pcaInfo.active_features,
            feature_scope: "pca_active",
            is_primary: true,
            accuracy: m.accuracy,
            precision: Number(((m.per_class.netral.precision + m.per_class.senang.precision + m.per_class.sedih.precision) / 300).toFixed(3)),
            recall: Number(((m.per_class.netral.recall + m.per_class.senang.recall + m.per_class.sedih.recall) / 300).toFixed(3)),
            f1: Number(((m.per_class.netral.f1 + m.per_class.senang.f1 + m.per_class.sedih.f1) / 300).toFixed(3)),
          },
        ];

    const varianceRatios = m.pca_explained_variance_ratios || (pcaInfo.variance_ratios || []);
    const compBody = document.getElementById("comparison-body");
    const featBody = document.getElementById("feature-list-body");
    const searchInput = document.getElementById("feature-search");
    const btnModelFeat = document.getElementById("btn-view-model-features");
    const btnHogFeat = document.getElementById("btn-view-hog-features");
    const btnPrev = document.getElementById("btn-feat-prev");
    const btnNext = document.getElementById("btn-feat-next");
    const btnAll = document.getElementById("btn-feat-all");
    const pageInfo = document.getElementById("feature-page-info");

    let selectedIndex = Math.max(0, comparisons.findIndex((c) => c.is_primary));
    let viewMode = "model"; // "model" | "hog_all"
    let page = 1;
    let showAll = false;
    const PAGE_SIZE = 100;

    function renderComparisonRows() {
      compBody.innerHTML = comparisons
        .map((c, idx) => {
          const checked = idx === selectedIndex;
          return `
            <tr data-idx="${idx}" class="${checked ? "selected-row" : ""}">
              <td><input type="checkbox" class="row-check" ${checked ? "checked" : ""} aria-label="Pilih ${c.model}" /></td>
              <td><strong>${c.model}</strong>${c.is_primary ? ' <span class="muted small">(Utama)</span>' : ""}</td>
              <td>${c.features}</td>
              <td>${c.selection}</td>
              <td class="num-col">${Number(c.num_features).toLocaleString("id-ID")}</td>
              <td class="num-col"><strong>${Number(c.accuracy).toFixed(2)}%</strong></td>
              <td class="num-col">${Number(c.precision).toFixed(3)}</td>
              <td class="num-col">${Number(c.recall).toFixed(3)}</td>
              <td class="num-col"><strong>${Number(c.f1).toFixed(3)}</strong></td>
            </tr>
          `;
        })
        .join("");

      compBody.querySelectorAll("tr").forEach((tr) => {
        tr.addEventListener("click", () => {
          selectedIndex = Number(tr.dataset.idx);
          viewMode = "model";
          page = 1;
          showAll = false;
          btnModelFeat.classList.add("active");
          btnHogFeat.classList.remove("active");
          renderComparisonRows();
          renderSelectedDetail();
        });
      });
    }

    function renderFeatureTable() {
      const comp = comparisons[selectedIndex];
      const baseRows =
        viewMode === "hog_all"
          ? getAllHogRows()
          : getModelFeatureRows(comp, pcaInfo, varianceRatios);

      const q = searchInput.value.trim().toLowerCase();
      const indexed = baseRows.map((r, i) => ({ no: i + 1, ...r }));
      const filtered = q
        ? indexed.filter(
            (r) =>
              r.name.toLowerCase().includes(q) ||
              r.jenis.toLowerCase().includes(q) ||
              r.code.toLowerCase().includes(q)
          )
        : indexed;

      const total = filtered.length;
      const totalPages = Math.max(1, Math.ceil(total / PAGE_SIZE));
      if (page > totalPages) page = totalPages;

      const slice = showAll
        ? filtered
        : filtered.slice((page - 1) * PAGE_SIZE, page * PAGE_SIZE);

      featBody.innerHTML = slice
        .map(
          (r) => `
          <tr>
            <td class="num-col">${r.no}</td>
            <td>${r.name}</td>
            <td>${r.jenis}</td>
            <td>${r.code}</td>
          </tr>
        `
        )
        .join("");

      if (total === 0) {
        featBody.innerHTML = `<tr><td colspan="4" class="muted">Tidak ada fitur yang cocok dengan pencarian.</td></tr>`;
        pageInfo.textContent = "0 fitur ditemukan";
      } else if (showAll) {
        pageInfo.textContent = `Menampilkan semua ${total.toLocaleString("id-ID")} fitur`;
      } else {
        const startNo = (page - 1) * PAGE_SIZE + 1;
        const endNo = Math.min(page * PAGE_SIZE, total);
        pageInfo.textContent = `Menampilkan ${startNo}–${endNo} dari ${total.toLocaleString("id-ID")} fitur (Hal. ${page}/${totalPages})`;
      }

      btnPrev.disabled = showAll || page <= 1;
      btnNext.disabled = showAll || page >= totalPages;
      btnAll.textContent = showAll ? "Batasi 100/Hal." : "Tampilkan Semua";
    }

    function renderSelectedDetail() {
      const comp = comparisons[selectedIndex];
      document.getElementById("sel-model-title").textContent =
        `${comp.model} · ${comp.features} · ${comp.selection}`;
      document.getElementById("sel-acc").textContent = `${Number(comp.accuracy).toFixed(2)}%`;
      document.getElementById("sel-prec").textContent = Number(comp.precision).toFixed(3);
      document.getElementById("sel-rec").textContent = Number(comp.recall).toFixed(3);
      document.getElementById("sel-f1").textContent = Number(comp.f1).toFixed(3);

      const hogNote =
        comp.feature_scope === "hog_8x8"
          ? `HOG Full 8×8: ${hogInfo.full_8x8}`
          : `Ekstraksi HOG: ${hogTotal.toLocaleString("id-ID")} (8×8: ${hogInfo.full_8x8}, 6×6: ${hogInfo.full_6x6.toLocaleString("id-ID")}, Mulut: ${hogInfo.mouth}, Alis: ${hogInfo.brow})`;
      document.getElementById("sel-feature-summary").innerHTML =
        `${Number(comp.num_features).toLocaleString("id-ID")} fitur dipakai <span>— ${hogNote}</span>`;

      renderFeatureTable();
    }

    btnModelFeat.onclick = () => {
      viewMode = "model";
      page = 1;
      showAll = false;
      btnModelFeat.classList.add("active");
      btnHogFeat.classList.remove("active");
      renderFeatureTable();
    };
    btnHogFeat.onclick = () => {
      viewMode = "hog_all";
      page = 1;
      showAll = false;
      btnHogFeat.classList.add("active");
      btnModelFeat.classList.remove("active");
      renderFeatureTable();
    };
    searchInput.oninput = () => {
      page = 1;
      renderFeatureTable();
    };
    btnPrev.onclick = () => {
      if (page > 1) {
        page--;
        renderFeatureTable();
      }
    };
    btnNext.onclick = () => {
      page++;
      renderFeatureTable();
    };
    btnAll.onclick = () => {
      showAll = !showAll;
      page = 1;
      renderFeatureTable();
    };

    renderComparisonRows();
    renderSelectedDetail();
  }

  // Init
  refreshStatus();
  loadDatasetSamples();
})();
