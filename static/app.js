window.corpusApp = function corpusApp() {
  const SUPPORTED_EXTS = new Set([".txt", ".md", ".docx"]);

  function hasSupportedExt(name) {
    const idx = name.lastIndexOf(".");
    if (idx < 0) return false;
    return SUPPORTED_EXTS.has(name.slice(idx).toLowerCase());
  }

  async function readAllDirectoryEntries(dirReader) {
    const all = [];
    while (true) {
      const batch = await new Promise((resolve, reject) =>
        dirReader.readEntries(resolve, reject)
      );
      if (!batch || batch.length === 0) break;
      all.push(...batch);
    }
    return all;
  }

  async function collectEntryFiles(entry) {
    if (!entry) return [];
    if (entry.isFile) {
      const file = await new Promise((resolve, reject) => entry.file(resolve, reject));
      return hasSupportedExt(file.name) ? [file] : [];
    }
    if (entry.isDirectory) {
      const entries = await readAllDirectoryEntries(entry.createReader());
      const nested = await Promise.all(entries.map(collectEntryFiles));
      return nested.flat();
    }
    return [];
  }

  function extractDownloadFilename(contentDisposition, fallback) {
    if (!contentDisposition) return fallback;
    const utf8Match = contentDisposition.match(/filename\*=UTF-8''([^;]+)/i);
    if (utf8Match) return decodeURIComponent(utf8Match[1]);
    const plainMatch = contentDisposition.match(/filename="?([^";]+)"?/i);
    return plainMatch ? plainMatch[1] : fallback;
  }

  return {
    activeTool: "aligner", // "aligner" | "splitter"
    importingFromSplitter: false,

    view: "setup", // "setup" | "progress" | "results"
    dragOver: null,
    showAdvanced: false,
    showLogs: false,
    submitting: false,
    previewLoading: false,

    languages: [
      { code: "en", label: "English (en)" },
      { code: "fa", label: "Persian (fa)" },
      { code: "ar", label: "Arabic (ar)" },
      { code: "de", label: "German (de)" },
      { code: "fr", label: "French (fr)" },
      { code: "es", label: "Spanish (es)" },
      { code: "tr", label: "Turkish (tr)" },
      { code: "ru", label: "Russian (ru)" },
    ],

    stageSteps: [
      { id: "load", label: "Load", hint: "Read & normalize chapters" },
      { id: "segment", label: "Segment", hint: "Book rules / SaT boundaries" },
      { id: "align", label: "Align", hint: "LaBSE + margin-aware DP" },
      { id: "score_export", label: "Score", hint: "Triage & package corpus" },
    ],

    resultTabs: [
      { id: "review", label: "Needs Review" },
      { id: "accepted", label: "Accepted" },
      { id: "dropped", label: "Dropped" },
      { id: "all", label: "All Pairs" },
      { id: "chapters", label: "Chapter Map" },
    ],

    config: {
      src_lang: "en",
      tgt_lang: "fa",
      sat_model: "rules",
      accept_threshold: 0.60,
      review_threshold: 0.42,
      min_length_ratio: 0.25,
      max_length_ratio: 3.50,
      use_cache: true,
    },

    jobLabel: "",
    srcFiles: [],
    tgtFiles: [],
    pairingPreview: null,
    recentJobs: [],

    // Job Rename & Delete state
    renamingJobId: null,
    renameJobDraft: "",
    confirmDeleteJobId: null,
    busyJobId: null,
    confirmCleanInactive: false,
    cleaningInactive: false,
    renamingActiveJob: false,
    confirmDeleteActiveJob: false,

    // Multi-job General Corpus Export state
    selectedJobIds: [],
    corpusExport: {
      name: "general_corpus",
      fmt: "mizan_bundle",
      include_review: false,
      deduplicate: true,
      min_similarity: "",
      include_splits: false,
      exporting: false,
    },

    // Active job state
    activeJob: null,
    eventSource: null,
    progress: {
      stage: "queued",
      percent: 0,
      message: "",
      details: {},
      logs_tail: [],
      error: null,
      terminal: false,
    },

    // Review & results state
    summary: null,
    activeTab: "review",
    filterChapter: "",
    searchQuery: "",
    pairs: [],
    pairsTotal: 0,
    pairsLimit: 200,
    pairsLoading: false,
    selectedIdx: 0,
    editingId: null,
    editSrc: "",
    editTgt: "",
    busyPairId: null,
    exportIncludeReview: false,

    toast: { show: false, message: "", type: "info", timer: null },

    // First-run LaBSE model download state
    modelStatus: {
      state: "ready", // "ready" | "not_downloaded" | "downloading" | "error"
      percent: 100,
      downloaded_bytes: 0,
      total_bytes: 0,
      current_file: "",
      message: "",
      error: null,
      device: "",
      device_label: "",
    },
    modelPollTimer: null,

    async init() {
      await Promise.all([this.fetchRecentJobs(), this.checkModelStatus()]);
    },

    formatBytes(bytes) {
      const n = Number(bytes) || 0;
      if (n >= 1024 ** 3) return (n / 1024 ** 3).toFixed(2) + " GB";
      if (n >= 1024 ** 2) return (n / 1024 ** 2).toFixed(1) + " MB";
      if (n >= 1024) return (n / 1024).toFixed(0) + " KB";
      return n + " B";
    },

    async checkModelStatus() {
      try {
        const res = await fetch("/api/model/status");
        if (!res.ok) return;
        const data = await res.json();
        const prevState = this.modelStatus.state;
        this.modelStatus = { ...this.modelStatus, ...data };

        if (data.state === "not_downloaded") {
          await this.startModelDownload();
        } else if (data.state === "downloading") {
          this.scheduleModelPoll();
        } else {
          this.stopModelPoll();
          if (prevState === "downloading" && data.state === "ready") {
            this.showToast("LaBSE alignment model downloaded and ready!");
          }
        }
      } catch (_) {
        // Non-fatal if backend is restarting
      }
    },

    async startModelDownload() {
      try {
        const res = await fetch("/api/model/download", { method: "POST" });
        if (!res.ok) return;
        const data = await res.json();
        this.modelStatus = { ...this.modelStatus, ...data };
        if (data.state === "downloading") {
          this.scheduleModelPoll();
        }
      } catch (err) {
        this.modelStatus.state = "error";
        this.modelStatus.error = err?.message || "Failed to start model download.";
      }
    },

    scheduleModelPoll() {
      if (this.modelPollTimer) return;
      this.modelPollTimer = setInterval(() => {
        this.checkModelStatus();
      }, 500);
    },

    stopModelPoll() {
      if (this.modelPollTimer) {
        clearInterval(this.modelPollTimer);
        this.modelPollTimer = null;
      }
    },

    showToast(message, type = "info") {
      clearTimeout(this.toast.timer);
      this.toast.message = message;
      this.toast.type = type;
      this.toast.show = true;
      this.toast.timer = setTimeout(() => {
        this.toast.show = false;
      }, 4200);
    },

    goHome() {
      this.closeEventSource();
      this.activeTool = "aligner";
      this.view = "setup";
      this.renamingActiveJob = false;
      this.confirmDeleteActiveJob = false;
      this.fetchRecentJobs();
    },

    // --- Job Rename & Delete ---
    isJobDeletable(job) {
      const st = job?.progress?.stage;
      return st === "completed" || st === "failed" || st === "cancelled";
    },

    inactiveJobs() {
      return this.recentJobs.filter((j) => {
        const st = j.progress?.stage;
        return st === "failed" || st === "cancelled";
      });
    },

    startRenameJob(job) {
      this.confirmDeleteJobId = null;
      this.renamingJobId = job.job_id;
      this.renameJobDraft = job.job_label || "";
      this.$nextTick(() => {
        const el = document.getElementById(`rename-job-${job.job_id}`);
        if (el) {
          el.focus();
          el.select();
        }
      });
    },

    cancelRenameJob() {
      this.renamingJobId = null;
      this.renameJobDraft = "";
    },

    async saveRenameJob(job) {
      const nextLabel = (this.renameJobDraft || "").trim();
      if (!nextLabel) {
        this.showToast("Job name cannot be empty.", "error");
        return;
      }
      if (this.busyJobId === job.job_id) return;
      this.busyJobId = job.job_id;
      try {
        const res = await fetch(`/api/jobs/${job.job_id}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ job_label: nextLabel }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Failed to rename job.");

        const idx = this.recentJobs.findIndex((j) => j.job_id === job.job_id);
        if (idx >= 0) this.recentJobs[idx] = data;
        if (this.activeJob?.job_id === job.job_id) {
          this.activeJob = data;
        }
        this.renamingJobId = null;
        this.renameJobDraft = "";
        this.showToast(`Renamed job to "${data.job_label}".`);
      } catch (err) {
        this.showToast(err.message || "Could not rename job.", "error");
      } finally {
        this.busyJobId = null;
      }
    },

    requestDeleteJob(job) {
      if (!this.isJobDeletable(job)) return;
      this.renamingJobId = null;
      this.confirmDeleteJobId = job.job_id;
    },

    cancelDeleteJob() {
      this.confirmDeleteJobId = null;
    },

    async confirmDeleteJob(job) {
      if (this.busyJobId === job.job_id) return;
      this.busyJobId = job.job_id;
      try {
        const res = await fetch(`/api/jobs/${job.job_id}`, { method: "DELETE" });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Failed to delete job.");

        this.recentJobs = this.recentJobs.filter((j) => j.job_id !== job.job_id);
        this.selectedJobIds = this.selectedJobIds.filter((id) => id !== job.job_id);
        if (this.activeJob?.job_id === job.job_id) {
          this.activeJob = null;
        }
        this.confirmDeleteJobId = null;
        this.showToast(`Deleted "${job.job_label}".`);
      } catch (err) {
        this.showToast(err.message || "Could not delete job.", "error");
      } finally {
        this.busyJobId = null;
      }
    },

    async cleanInactiveJobs() {
      if (this.cleaningInactive) return;
      const targets = [...this.inactiveJobs()];
      if (targets.length === 0) {
        this.confirmCleanInactive = false;
        return;
      }
      this.cleaningInactive = true;
      let removed = 0;
      try {
        for (const job of targets) {
          const res = await fetch(`/api/jobs/${job.job_id}`, { method: "DELETE" });
          if (res.ok) {
            removed += 1;
            this.recentJobs = this.recentJobs.filter((j) => j.job_id !== job.job_id);
            this.selectedJobIds = this.selectedJobIds.filter((id) => id !== job.job_id);
          }
        }
        this.confirmCleanInactive = false;
        this.showToast(`Deleted ${removed} failed/cancelled job(s).`);
      } catch (err) {
        this.showToast(err.message || "Cleanup failed.", "error");
      } finally {
        this.cleaningInactive = false;
      }
    },

    startRenameActiveJob() {
      if (!this.activeJob) return;
      this.confirmDeleteActiveJob = false;
      this.renamingActiveJob = true;
      this.renameJobDraft = this.activeJob.job_label || "";
      this.$nextTick(() => {
        const el = document.getElementById("rename-active-job-input");
        if (el) {
          el.focus();
          el.select();
        }
      });
    },

    async saveRenameActiveJob() {
      if (!this.activeJob) return;
      await this.saveRenameJob(this.activeJob);
      if (this.renamingJobId === null) {
        this.renamingActiveJob = false;
      }
    },

    async deleteActiveJob() {
      if (!this.activeJob) return;
      const target = this.activeJob;
      await this.confirmDeleteJob(target);
      if (!this.activeJob) {
        this.confirmDeleteActiveJob = false;
        this.goHome();
      }
    },

    // --- Direct Handoff from Unmodified FolioSplit Iframe ---
    async sendFromSplitter(side) {
      if (this.importingFromSplitter) return;
      const frame = document.getElementById("splitterFrame");
      const win = frame?.contentWindow;
      if (!win) {
        this.showToast("PDF Splitter is still loading. Try again in a moment.", "error");
        return;
      }

      let splitterState = null;
      try {
        splitterState = win.eval("typeof state !== 'undefined' ? state : null");
      } catch (err) {
        this.showToast("Could not read FolioSplit state. Ensure static/splitter.html is present.", "error");
        return;
      }

      if (!splitterState || !Array.isArray(splitterState.chapters) || splitterState.chapters.length === 0) {
        this.showToast("Open a PDF in FolioSplit first so chapters are detected.", "error");
        return;
      }

      const selected = splitterState.chapters.filter((c) => c.selected);
      if (selected.length === 0) {
        this.showToast("Select at least one chapter in FolioSplit before sending.", "error");
        return;
      }

      this.importingFromSplitter = true;
      try {
        const files = [];
        const usedNames = new Set();

        for (let i = 0; i < selected.length; i++) {
          const chap = selected[i];
          const text =
            typeof win.extractCleanChapterText === "function"
              ? win.extractCleanChapterText(chap)
              : "";
          if (!text || !text.trim()) continue;

          let fname =
            typeof win.formatChapterFilename === "function"
              ? win.formatChapterFilename(chap).replace(/\.(pdf|txt)$/i, "") + ".txt"
              : `Chapter_${chap.number}.txt`;

          if (usedNames.has(fname.toLowerCase())) {
            fname = fname.replace(/\.txt$/i, `_${i + 1}.txt`);
          }
          usedNames.add(fname.toLowerCase());

          files.push(new File([text], fname, { type: "text/plain;charset=utf-8" }));
        }

        if (files.length === 0) {
          this.showToast("Selected chapters contained no extractable body text.", "error");
          return;
        }

        const detectedLang = splitterState.bookLang;
        if (detectedLang && this.languages.some((l) => l.code === detectedLang)) {
          if (side === "src") {
            if (this.config.tgt_lang === detectedLang) {
              this.config.tgt_lang = this.config.src_lang;
            }
            this.config.src_lang = detectedLang;
          } else {
            if (this.config.src_lang === detectedLang) {
              this.config.src_lang = this.config.tgt_lang;
            }
            this.config.tgt_lang = detectedLang;
          }
        }

        if (side === "src") {
          this.srcFiles = files;
        } else {
          this.tgtFiles = files;
        }

        if (!this.jobLabel.trim() && splitterState.filename) {
          this.jobLabel = splitterState.filename.replace(/\.pdf$/i, "").trim();
        }

        this.activeTool = "aligner";
        this.view = "setup";
        await this.refreshPairingPreview();

        const targetLabel = side === "src" ? "Source" : "Target";
        this.showToast(`Loaded ${files.length} clean chapter(s) from FolioSplit into ${targetLabel}.`);
      } catch (err) {
        this.showToast(err.message || "Failed to transfer chapters from FolioSplit.", "error");
      } finally {
        this.importingFromSplitter = false;
      }
    },

    swapLanguages() {
      const tmp = this.config.src_lang;
      this.config.src_lang = this.config.tgt_lang;
      this.config.tgt_lang = tmp;
      this.refreshPairingPreview();
    },

    clearFiles(side) {
      if (side === "src") this.srcFiles = [];
      else this.tgtFiles = [];
      this.refreshPairingPreview();
    },

    handleFileInput(event, side) {
      const picked = Array.from(event.target.files || []).filter((f) =>
        hasSupportedExt(f.name)
      );
      if (picked.length === 0) {
        this.showToast("No supported files (.txt, .md, .docx) found.", "error");
        return;
      }
      if (side === "src") this.srcFiles = picked;
      else this.tgtFiles = picked;
      event.target.value = "";
      this.refreshPairingPreview();
    },

    async handleDrop(event, side) {
      this.dragOver = null;
      const items = Array.from(event.dataTransfer?.items || []);
      let collected = [];

      if (items.length > 0 && typeof items[0].webkitGetAsEntry === "function") {
        const entries = items.map((i) => i.webkitGetAsEntry()).filter(Boolean);
        const nested = await Promise.all(entries.map(collectEntryFiles));
        collected = nested.flat();
      } else {
        collected = Array.from(event.dataTransfer?.files || []).filter((f) =>
          hasSupportedExt(f.name)
        );
      }

      if (collected.length === 0) {
        this.showToast("Drop .txt, .md, or .docx files (or folders containing them).", "error");
        return;
      }
      if (side === "src") this.srcFiles = collected;
      else this.tgtFiles = collected;
      this.refreshPairingPreview();
    },

    async refreshPairingPreview() {
      if (this.srcFiles.length === 0 || this.tgtFiles.length === 0) {
        this.pairingPreview = null;
        return;
      }
      this.previewLoading = true;
      try {
        const res = await fetch("/api/preview-pairing", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            src_filenames: this.srcFiles.map((f) => f.webkitRelativePath || f.name),
            tgt_filenames: this.tgtFiles.map((f) => f.webkitRelativePath || f.name),
            src_lang: this.config.src_lang,
            tgt_lang: this.config.tgt_lang,
          }),
        });
        if (!res.ok) throw new Error("Failed to preview chapter pairing.");
        this.pairingPreview = await res.json();
      } catch (err) {
        this.showToast(err.message || "Preview error", "error");
      } finally {
        this.previewLoading = false;
      }
    },

    canSubmit() {
      return (
        this.srcFiles.length > 0 &&
        this.tgtFiles.length > 0 &&
        (this.pairingPreview === null || (this.pairingPreview.pairs?.length || 0) > 0)
      );
    },

    async startBuild() {
      if (!this.canSubmit() || this.submitting) return;
      this.submitting = true;

      try {
        const fd = new FormData();
        for (const file of this.srcFiles) {
          fd.append("src_files", file, file.webkitRelativePath || file.name);
        }
        for (const file of this.tgtFiles) {
          fd.append("tgt_files", file, file.webkitRelativePath || file.name);
        }
        fd.append("src_lang", this.config.src_lang);
        fd.append("tgt_lang", this.config.tgt_lang);
        fd.append("sat_model", this.config.sat_model);
        fd.append("accept_threshold", String(this.config.accept_threshold));
        fd.append("review_threshold", String(this.config.review_threshold));
        fd.append("min_length_ratio", String(this.config.min_length_ratio));
        fd.append("max_length_ratio", String(this.config.max_length_ratio));
        fd.append("use_cache", String(this.config.use_cache));
        if (this.jobLabel.trim()) fd.append("job_label", this.jobLabel.trim());

        const res = await fetch("/api/jobs", { method: "POST", body: fd });
        const data = await res.json();
        if (!res.ok) {
          const msg =
            typeof data.detail === "string"
              ? data.detail
              : data.detail?.message || "Failed to start job.";
          throw new Error(msg);
        }

        this.activeJob = data;
        this.progress = {
          stage: data.progress.stage,
          percent: data.progress.percent,
          message: data.progress.message,
          details: data.progress.details || {},
          logs_tail: data.logs || [],
          error: data.error,
          terminal: false,
        };
        this.view = "progress";
        this.subscribeProgress(data.job_id);
      } catch (err) {
        this.showToast(err.message || "Could not create job.", "error");
      } finally {
        this.submitting = false;
      }
    },

    async fetchRecentJobs() {
      try {
        const res = await fetch("/api/jobs");
        if (!res.ok) return;
        const data = await res.json();
        this.recentJobs = data.jobs || [];
        const validCompleted = new Set(this.completedJobs().map((j) => j.job_id));
        this.selectedJobIds = this.selectedJobIds.filter((id) => validCompleted.has(id));
        if (this.inactiveJobs().length === 0) {
          this.confirmCleanInactive = false;
        }
      } catch (_) {}
    },

    // --- Multi-Job General Corpus Selection & Export ---
    completedJobs() {
      return this.recentJobs.filter((j) => j.progress?.stage === "completed");
    },

    isJobSelected(jobId) {
      return this.selectedJobIds.includes(jobId);
    },

    toggleJobSelection(jobId) {
      const idx = this.selectedJobIds.indexOf(jobId);
      if (idx >= 0) {
        this.selectedJobIds.splice(idx, 1);
      } else {
        this.selectedJobIds.push(jobId);
      }
    },

    selectAllCompletedJobs() {
      this.selectedJobIds = this.completedJobs().map((j) => j.job_id);
    },

    clearSelectedJobs() {
      this.selectedJobIds = [];
    },

    selectedPairsEstimate() {
      const selected = new Set(this.selectedJobIds);
      let total = 0;
      for (const job of this.recentJobs) {
        if (!selected.has(job.job_id) || !job.summary) continue;
        total += job.summary.accepted || 0;
        if (this.corpusExport.include_review || this.corpusExport.min_similarity !== "") {
          total += job.summary.review || 0;
        }
      }
      return total;
    },

    async exportGeneralCorpus() {
      if (this.selectedJobIds.length === 0 || this.corpusExport.exporting) return;
      this.corpusExport.exporting = true;

      try {
        const minSimVal =
          this.corpusExport.min_similarity === "" || this.corpusExport.min_similarity === null
            ? null
            : Number(this.corpusExport.min_similarity);

        const payload = {
          job_ids: this.selectedJobIds,
          corpus_name: (this.corpusExport.name || "general_corpus").trim(),
          fmt: this.corpusExport.fmt,
          include_review: Boolean(this.corpusExport.include_review),
          deduplicate: Boolean(this.corpusExport.deduplicate),
          min_similarity: Number.isFinite(minSimVal) ? minSimVal : null,
          include_splits: Boolean(this.corpusExport.include_splits),
        };

        const res = await fetch("/api/corpus/export", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });

        if (!res.ok) {
          let errMsg = "General corpus export failed.";
          try {
            const errData = await res.json();
            if (typeof errData.detail === "string") errMsg = errData.detail;
          } catch (_) {}
          throw new Error(errMsg);
        }

        const blob = await res.blob();
        const fallbackExt =
          this.corpusExport.fmt === "mizan_bundle" || this.corpusExport.fmt === "moses_zip"
            ? "zip"
            : this.corpusExport.fmt;
        const filename = extractDownloadFilename(
          res.headers.get("Content-Disposition"),
          `${payload.corpus_name}.${fallbackExt}`
        );

        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = filename;
        document.body.appendChild(a);
        a.click();
        a.remove();
        URL.revokeObjectURL(url);

        const exportedPairs = res.headers.get("X-Corpus-Pairs");
        const dupes = res.headers.get("X-Corpus-Duplicates-Removed");
        const details = exportedPairs
          ? `Exported ${Number(exportedPairs).toLocaleString()} pairs (${dupes || 0} dupes removed).`
          : `Downloaded ${filename}.`;
        this.showToast(details);
      } catch (err) {
        this.showToast(err.message || "Corpus export error.", "error");
      } finally {
        this.corpusExport.exporting = false;
      }
    },

    async openJob(jobId) {
      try {
        const res = await fetch(`/api/jobs/${jobId}`);
        if (!res.ok) throw new Error("Job not found.");
        const job = await res.json();
        this.activeJob = job;
        this.summary = job.summary;
        this.activeTool = "aligner";
        this.renamingActiveJob = false;
        this.confirmDeleteActiveJob = false;

        if (job.progress.stage === "completed") {
          this.enterResultsView();
        } else {
          this.progress = {
            stage: job.progress.stage,
            percent: job.progress.percent,
            message: job.progress.message,
            details: job.progress.details || {},
            logs_tail: (job.logs || []).slice(-15),
            error: job.error,
            terminal: ["completed", "failed", "cancelled"].includes(job.progress.stage),
          };
          this.view = "progress";
          if (!this.progress.terminal) {
            this.subscribeProgress(job.job_id);
          }
        }
      } catch (err) {
        this.showToast(err.message || "Failed to load job.", "error");
      }
    },

    closeEventSource() {
      if (this.eventSource) {
        this.eventSource.close();
        this.eventSource = null;
      }
    },

    subscribeProgress(jobId) {
      this.closeEventSource();
      const es = new EventSource(`/api/jobs/${jobId}/events`);
      this.eventSource = es;

      es.onmessage = async (evt) => {
        try {
          const payload = JSON.parse(evt.data);
          this.progress = payload;
          if (payload.summary) this.summary = payload.summary;

          if (payload.terminal) {
            this.closeEventSource();
            if (payload.stage === "completed") {
              const res = await fetch(`/api/jobs/${jobId}`);
              if (res.ok) {
                this.activeJob = await res.json();
                this.summary = this.activeJob.summary;
              }
              this.enterResultsView();
            }
          }
        } catch (_) {}
      };

      es.onerror = () => {
        if (this.progress.terminal) this.closeEventSource();
      };
    },

    async cancelActiveJob() {
      if (!this.activeJob) return;
      try {
        await fetch(`/api/jobs/${this.activeJob.job_id}/cancel`, { method: "POST" });
        this.showToast("Cancellation requested…");
      } catch (_) {}
    },

    enterResultsView() {
      this.view = "results";
      this.filterChapter = "";
      this.searchQuery = "";
      this.editingId = null;
      this.selectedIdx = 0;
      this.activeTab = (this.summary?.review || 0) > 0 ? "review" : "accepted";
      this.fetchPairs();
    },

    switchTab(tabId) {
      this.activeTab = tabId;
      this.editingId = null;
      this.selectedIdx = 0;
      this.pairsLimit = 200;
      if (tabId !== "chapters") {
        this.fetchPairs();
      }
    },

    async fetchPairs() {
      if (!this.activeJob) return;
      this.pairsLoading = true;
      try {
        const params = new URLSearchParams();
        if (["review", "accepted", "dropped"].includes(this.activeTab)) {
          params.set("status", this.activeTab);
        }
        if (this.filterChapter !== "") {
          params.set("chapter_index", this.filterChapter);
        }
        if (this.searchQuery.trim()) {
          params.set("q", this.searchQuery.trim());
        }
        params.set("limit", String(this.pairsLimit));

        const res = await fetch(
          `/api/jobs/${this.activeJob.job_id}/pairs?${params.toString()}`
        );
        if (!res.ok) throw new Error("Failed to load pairs.");
        const data = await res.json();
        this.pairs = data.pairs || [];
        this.pairsTotal = data.total || 0;
        if (data.summary) this.summary = data.summary;
        if (this.selectedIdx >= this.pairs.length) {
          this.selectedIdx = Math.max(0, this.pairs.length - 1);
        }
      } catch (err) {
        this.showToast(err.message || "Error loading pairs.", "error");
      } finally {
        this.pairsLoading = false;
      }
    },

    loadMorePairs() {
      this.pairsLimit += 200;
      this.fetchPairs();
    },

    async setPairStatus(pair, newStatus, idx) {
      if (!this.activeJob || this.busyPairId === pair.id) return;
      this.busyPairId = pair.id;
      try {
        const res = await fetch(
          `/api/jobs/${this.activeJob.job_id}/pairs/${pair.id}`,
          {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ status: newStatus }),
          }
        );
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Update failed.");

        this.summary = data.summary;
        if (this.activeTab !== "all" && this.activeTab !== newStatus) {
          this.pairs.splice(idx, 1);
          this.pairsTotal = Math.max(0, this.pairsTotal - 1);
          if (this.selectedIdx >= this.pairs.length) {
            this.selectedIdx = Math.max(0, this.pairs.length - 1);
          }
        } else {
          this.pairs[idx] = data.pair;
        }
      } catch (err) {
        this.showToast(err.message || "Could not update pair.", "error");
      } finally {
        this.busyPairId = null;
      }
    },

    startEdit(pair) {
      this.editingId = pair.id;
      this.editSrc = pair.src_text;
      this.editTgt = pair.tgt_text;
    },

    cancelEdit() {
      this.editingId = null;
      this.editSrc = "";
      this.editTgt = "";
    },

    async saveEdit(pair, idx) {
      if (!this.activeJob || this.busyPairId === pair.id) return;
      this.busyPairId = pair.id;
      try {
        const res = await fetch(
          `/api/jobs/${this.activeJob.job_id}/pairs/${pair.id}`,
          {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              src_text: this.editSrc,
              tgt_text: this.editTgt,
            }),
          }
        );
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Failed to save edits.");

        this.summary = data.summary;
        this.editingId = null;

        if (this.activeTab !== "all" && data.pair.status !== this.activeTab) {
          this.pairs.splice(idx, 1);
          this.pairsTotal = Math.max(0, this.pairsTotal - 1);
          this.showToast(
            `Rescored (${data.pair.similarity.toFixed(2)}) → moved to ${data.pair.status}.`
          );
        } else {
          this.pairs[idx] = data.pair;
          this.showToast(`Saved & rescored (${data.pair.similarity.toFixed(2)}).`);
        }
      } catch (err) {
        this.showToast(err.message || "Failed to save edits.", "error");
      } finally {
        this.busyPairId = null;
      }
    },

    async mergeWithNext(pair, idx) {
      if (!this.activeJob || this.busyPairId === pair.id) return;
      this.busyPairId = pair.id;
      try {
        const res = await fetch(
          `/api/jobs/${this.activeJob.job_id}/pairs/${pair.id}/merge-next`,
          { method: "POST" }
        );
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Merge failed.");

        this.summary = data.summary;
        const nextIdx = this.pairs.findIndex((p) => p.id === data.removed_pair_id);
        if (nextIdx !== -1) {
          this.pairs.splice(nextIdx, 1);
          this.pairsTotal = Math.max(0, this.pairsTotal - 1);
        }

        const updatedIdx = this.pairs.findIndex((p) => p.id === pair.id);
        if (updatedIdx !== -1) {
          if (this.activeTab !== "all" && data.pair.status !== this.activeTab) {
            this.pairs.splice(updatedIdx, 1);
            this.pairsTotal = Math.max(0, this.pairsTotal - 1);
          } else {
            this.pairs[updatedIdx] = data.pair;
          }
        }
        this.showToast(
          `Merged (${data.pair.alignment_type}, sim ${data.pair.similarity.toFixed(2)}).`
        );
      } catch (err) {
        this.showToast(err.message || "Cannot merge pair.", "error");
      } finally {
        this.busyPairId = null;
      }
    },

    handleKeydown(event) {
      if (this.activeTool !== "aligner" || this.view !== "results" || this.activeTab === "chapters") {
        return;
      }
      const tag = (event.target?.tagName || "").toLowerCase();
      if (tag === "input" || tag === "textarea" || tag === "select") {
        if (event.key === "Escape" && this.editingId) {
          this.cancelEdit();
        }
        return;
      }
      if (this.pairs.length === 0) return;

      const key = event.key.toLowerCase();
      if (key === "j") {
        event.preventDefault();
        this.selectedIdx = Math.min(this.pairs.length - 1, this.selectedIdx + 1);
        this.scrollSelectedIntoView();
      } else if (key === "k") {
        event.preventDefault();
        this.selectedIdx = Math.max(0, this.selectedIdx - 1);
        this.scrollSelectedIntoView();
      } else if (key === "a") {
        event.preventDefault();
        const pair = this.pairs[this.selectedIdx];
        if (pair) this.setPairStatus(pair, "accepted", this.selectedIdx);
      } else if (key === "r") {
        event.preventDefault();
        const pair = this.pairs[this.selectedIdx];
        if (pair) this.setPairStatus(pair, "dropped", this.selectedIdx);
      } else if (key === "e") {
        event.preventDefault();
        const pair = this.pairs[this.selectedIdx];
        if (pair) this.startEdit(pair);
      }
    },

    scrollSelectedIntoView() {
      this.$nextTick(() => {
        const el = document.getElementById(`pair-row-${this.selectedIdx}`);
        if (el) el.scrollIntoView({ block: "nearest", behavior: "smooth" });
      });
    },

    exportUrl(fmt) {
      if (!this.activeJob) return "#";
      const params = new URLSearchParams({
        fmt,
        include_review: String(this.exportIncludeReview),
      });
      return `/api/jobs/${this.activeJob.job_id}/export?${params.toString()}`;
    },

    tabCount(tabId) {
      if (!this.summary) return null;
      if (tabId === "review") return this.summary.review;
      if (tabId === "accepted") return this.summary.accepted;
      if (tabId === "dropped") return this.summary.dropped;
      if (tabId === "all") return this.summary.total_pairs;
      if (tabId === "chapters") return this.activeJob?.chapter_pairs?.length ?? 0;
      return null;
    },

    stageIndex(stage) {
      const map = {
        queued: -1,
        load: 0,
        segment: 1,
        align: 2,
        score_export: 3,
        completed: 4,
      };
      return map[stage] ?? -1;
    },

    stepCardClass(idx) {
      const cur = this.stageIndex(this.progress.stage);
      if (cur > idx) return "bg-emerald-50 border-emerald-200 text-emerald-800";
      if (cur === idx) return "bg-indigo-50 border-indigo-400 text-indigo-800 ring-1 ring-indigo-200";
      return "bg-slate-50 border-slate-200 text-slate-500";
    },

    stageBadgeClass(stage) {
      if (stage === "completed") return "bg-emerald-100 text-emerald-800";
      if (stage === "failed") return "bg-rose-100 text-rose-800";
      if (stage === "cancelled") return "bg-slate-200 text-slate-700";
      return "bg-indigo-100 text-indigo-800";
    },

    simBadgeClass(sim) {
      const accept = this.activeJob?.config?.accept_threshold ?? this.config.accept_threshold;
      const review = this.activeJob?.config?.review_threshold ?? this.config.review_threshold;
      if (sim >= accept) return "bg-emerald-100 text-emerald-800";
      if (sim >= review) return "bg-amber-100 text-amber-800";
      return "bg-rose-100 text-rose-800";
    },
  };
};