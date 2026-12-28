from codecs import getincrementaldecoder
import json
import re

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, Signal


class ProcessingWorker(QObject):
    output_received = Signal(str)
    progress_received = Signal(dict)
    completed = Signal(int, bool)
    failed_to_start = Signal(str)
    abort_failed = Signal(str)

    def __init__(self, root, parent=None):
        super().__init__(parent)
        self.process = QProcess(self)
        self.decoder = getincrementaldecoder("utf-8")(errors="replace")
        self.pending = ""
        environment = QProcessEnvironment.systemEnvironment()
        environment.insert("PYTHONIOENCODING", "utf-8")
        environment.insert("PYTHONUNBUFFERED", "1")
        environment.insert("SILVER_PROGRESS", "1")
        environment.insert("SILVER_HYBRID_OCR", "1")
        for flag in ("SILVER_OCR_REGIONS", "SILVER_OCR_ENSEMBLE", "SILVER_OCR_NO_MARKS"):
            if not environment.contains(flag):
                environment.insert(flag, "1")
        self.process.setProcessEnvironment(environment)
        self.process.setWorkingDirectory(str(root))
        self.process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self.process.readyReadStandardOutput.connect(self.read_output)
        self.process.finished.connect(self.finish)
        self.process.errorOccurred.connect(self.handle_error)
        self.stop_process = QProcess(self)
        self.stop_process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self.stop_process.finished.connect(self.stop_finished)
        self.stop_process.errorOccurred.connect(self.stop_error)
        self.abort_requested = False

    @property
    def running(self):
        return self.process.state() != QProcess.ProcessState.NotRunning

    def start(self, python, template, raw_root, output, device, oda, *,
              tesseract=None, languages="vie+eng", project=None,
              vlm=False, vlm_model="", vlm_limit=30, archive_temp_dir=None, test_limit=None,
              cad_images_dir=None, export_ifc_elements=False, cad_unicode_debug=False,
              verify_source=False, proposed_labels=False, agents=None, agent_model="", agent_limit=500,
          llm_diacritic=False, llm_model="", llm_limit=0,
          aero=False, pdf_semantic=False, pdf_adaptive=False, word_adaptive=False,
          ppt_adaptive=False, text_adaptive=False, structured_adaptive=False,
              font_agents=False, font_model="",
              file_describe=False, describe_model="", similar_files=False,
              semantic_review=False, semantic_model="", no_content=False):
        args = [
            "-u", "-m", "core.processing.pipeline",
            "--raw-root", str(raw_root),
            "--output", str(output), "--ocr-device", device,
        ]
        if template or project:
            args.extend(["--template", str(template)] if template else ["--project", project])
        if no_content:
            args.append("--no-content")
        if test_limit is not None:
            args.extend(["--test-limit", str(test_limit)])
        if oda:
            args.extend(["--oda-path", str(oda)])
        if archive_temp_dir:
            args.extend(["--archive-temp-dir", str(archive_temp_dir)])
        if verify_source:
            args.append("--verify-source")
        if proposed_labels:
            args.append("--proposed-labels")
        if agents:
            args.extend(["--agents", *agents, "--agent-limit", str(agent_limit)])
            if agent_model:
                args.extend(["--agent-model", agent_model])
        if cad_images_dir:
            args.extend(["--cad-images-dir", str(cad_images_dir)])
        if export_ifc_elements:
            args.append("--export-ifc-elements")
        if cad_unicode_debug:
            args.append("--cad-unicode-debug")
        if tesseract:
            args.extend(["--tesseract-path", str(tesseract), "--tesseract-languages", languages])
        if vlm:
            args.extend(["--vlm", "--vlm-limit", str(vlm_limit)])
            if vlm_model:
                args.extend(["--vlm-model", vlm_model])
        if llm_diacritic:
            args.append("--llm-diacritic")
            if llm_model:
                args.extend(["--llm-model", llm_model])
            if llm_limit:
                args.extend(["--llm-limit", str(llm_limit)])
        if aero:
            args.append("--aero")
        if pdf_semantic:
            args.append("--pdf-semantic")
        if pdf_adaptive:
            args.append("--pdf-adaptive")
        if word_adaptive:
            args.append("--word-adaptive")
        if ppt_adaptive:
            args.append("--ppt-adaptive")
        if text_adaptive:
            args.append("--text-adaptive")
        if structured_adaptive:
            args.append("--structured-adaptive")
        if font_agents:
            args.append("--font-agents")
            if font_model:
                args.extend(["--font-model", font_model])
        if file_describe:
            args.append("--file-describe")
            if describe_model:
                args.extend(["--describe-model", describe_model])
        if semantic_review:
            args.append("--semantic-review")
            if semantic_model:
                args.extend(["--semantic-model", semantic_model])
        if similar_files:
            args.append("--similar-files")
        self.decoder.reset()
        self.pending = ""
        self.abort_requested = False
        self.process.start(str(python), args)

    def resume(self, python, output):
        self.decoder.reset()
        self.pending = ""
        self.abort_requested = False
        self.process.start(str(python), ["-u", "-m", "core.processing.pipeline", "--resume", "--output", str(output)])

    def retry_zip(self, python, output, archive_temp_dir):
        self.decoder.reset()
        self.pending = ""
        self.abort_requested = False
        args = ["-u", "-m", "core.processing.pipeline", "--retry-partial-zip", "--output", str(output)]
        if archive_temp_dir:
            args.extend(["--archive-temp-dir", str(archive_temp_dir)])
        self.process.start(str(python), args)

    def abort(self):
        pid = self.process.processId()
        if not pid or self.stop_process.state() != QProcess.ProcessState.NotRunning:
            return False
        self.abort_requested = True
        self.stop_process.start("taskkill.exe", ["/PID", str(pid), "/T", "/F"])
        return True

    def stop_finished(self, code, exit_status):
        message = bytes(self.stop_process.readAllStandardOutput()).decode(errors="replace").strip()
        if code and self.running:
            self.abort_requested = False
            self.abort_failed.emit(message or f"taskkill trả mã {code}.")

    def stop_error(self, error):
        if error == QProcess.ProcessError.FailedToStart and self.running:
            self.abort_requested = False
            self.abort_failed.emit(self.stop_process.errorString())

    def read_output(self, *, final=False):
        self.pending += self.decoder.decode(bytes(self.process.readAllStandardOutput()), final=final)
        lines = self.pending.split("\n")
        self.pending = lines.pop() if not final else ""
        log = []
        for index, line in enumerate(lines):
            prefix = "SILVER_PROGRESS "
            if line.startswith(prefix):
                try:
                    event = json.loads(line[len(prefix):])
                except ValueError:
                    pass
                else:
                    if isinstance(event, dict):
                        self.progress_received.emit(event)
                        continue
            ending = "" if final and index == len(lines) - 1 else "\n"
            log.append(re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", line) + ending)
        if log:
            self.output_received.emit("".join(log))

    def finish(self, code, exit_status):
        self.read_output(final=True)
        self.completed.emit(code, code == 0 and exit_status == QProcess.ExitStatus.NormalExit)

    def handle_error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self.failed_to_start.emit(self.process.errorString())
