import Cocoa
import Darwin

class AppDelegate: NSObject, NSApplicationDelegate {
    static let contextSizeOptions: [(value: Int, label: String)] = [
        (4096, "4096 (4k)"),
        (8192, "8192 (8k)"),
        (16384, "16384 (16k)"),
        (32768, "32768 (32k)"),
        (49152, "49152 (48k)"),
        (65536, "65536 (64k)"),
        (98304, "98304 (96k)"),
        (131072, "131072 (128k)"),
        (262144, "262144 (256k)"),
    ]

    var statusItem: NSStatusItem!
    var process: Process?
    var settingsWindow: NSWindow?

    // Configuration keys for UserDefaults
    let keyModelsDir = "hypura_models_dir"
    let keyPort = "hypura_port"
    let keyContext = "hypura_context"
    let keyIdleTimeout = "hypura_idle_timeout"
    let keyKvQuant = "hypura_kv_quant"
    let keyPrefillUbatch = "hypura_prefill_ubatch"
    let keyThinkingBudget = "hypura_thinking_budget"
    let keyStreamPrefillReasoning = "hypura_stream_prefill_reasoning"
    let keyAllowLan = "hypura_allow_lan"
    let keyKeepOnTop = "hypura_keep_on_top"

    func folderHasModels(_ path: String) -> Bool {
        let fm = FileManager.default
        let manifests = "\(path)/manifests"
        if fm.fileExists(atPath: manifests) {
            return true
        }
        guard let contents = try? fm.contentsOfDirectory(atPath: path) else { return false }
        return contents.contains(where: { $0.hasSuffix(".gguf") })
    }

    func detectOllamaModelsDir() -> String? {
        let fm = FileManager.default
        let home = NSHomeDirectory()
        let defaultOllama = "\(home)/.ollama/models"
        if fm.fileExists(atPath: defaultOllama) {
            return defaultOllama
        }
        if let env = ProcessInfo.processInfo.environment["OLLAMA_MODELS"], fm.fileExists(atPath: env) {
            return env
        }
        return nil
    }

    var modelsDir: String {
        get {
            // 1. If user previously saved a custom directory and it exists, use it
            if let saved = UserDefaults.standard.string(forKey: keyModelsDir), !saved.isEmpty {
                if saved != "/Volumes/RealtekData/OllamaModels" && FileManager.default.fileExists(atPath: saved) {
                    return saved
                }
            }

            // 2. Automatically detect and prioritize standard Ollama models folder if it exists
            if let ollamaDir = detectOllamaModelsDir() {
                return ollamaDir
            }

            // 3. Fallback to /Volumes/RealtekData/models if exists
            if FileManager.default.fileExists(atPath: "/Volumes/RealtekData/models") {
                return "/Volumes/RealtekData/models"
            }

            return "\(NSHomeDirectory())/.ollama/models"
        }
        set {
            UserDefaults.standard.set(newValue, forKey: keyModelsDir)
        }
    }

    var port: Int {
        get {
            let p = UserDefaults.standard.integer(forKey: keyPort)
            return p > 0 ? p : 6000
        }
        set {
            UserDefaults.standard.set(newValue, forKey: keyPort)
        }
    }

    var defaultContext: Int {
        get {
            let c = UserDefaults.standard.integer(forKey: keyContext)
            return c > 0 ? c : 32768
        }
        set {
            UserDefaults.standard.set(newValue, forKey: keyContext)
        }
    }

    var idleTimeout: Int {
        get {
            let t = UserDefaults.standard.integer(forKey: keyIdleTimeout)
            return t > 0 ? t : 1800
        }
        set {
            UserDefaults.standard.set(newValue, forKey: keyIdleTimeout)
        }
    }

    var kvQuant: String {
        get {
            let q = UserDefaults.standard.string(forKey: keyKvQuant) ?? ""
            return !q.isEmpty ? q : "q8_0"
        }
        set {
            UserDefaults.standard.set(newValue, forKey: keyKvQuant)
        }
    }

    static let prefillUbatchOptions: [(label: String, value: Int)] = [
        ("Auto (1024 Hybrid / 2048 GPU)", 0),
        ("512 (Low Memory)", 512),
        ("1024 (Balanced)", 1024),
        ("2048 (Fast NVMe, +1 GB RAM)", 2048),
        ("4096 (32 GB+ Macs Only)", 4096),
    ]

    var prefillUbatch: Int {
        get {
            return UserDefaults.standard.integer(forKey: keyPrefillUbatch)
        }
        set {
            UserDefaults.standard.set(newValue, forKey: keyPrefillUbatch)
        }
    }

    static let thinkingBudgetOptions: [(label: String, value: Int)] = [
        ("Auto (Effort: Low 1K / Med 2K / High 4K)", 0),
        ("Off (Disable Thinking)", -1),
        ("512 tokens (Minimal)", 512),
        ("1024 tokens (Low)", 1024),
        ("2048 tokens (Medium)", 2048),
        ("4096 tokens (High)", 4096),
    ]

    var thinkingBudget: Int {
        get {
            return UserDefaults.standard.integer(forKey: keyThinkingBudget)
        }
        set {
            UserDefaults.standard.set(newValue, forKey: keyThinkingBudget)
        }
    }

    var streamPrefillReasoning: Bool {
        get {
            if UserDefaults.standard.object(forKey: keyStreamPrefillReasoning) == nil {
                return true
            }
            return UserDefaults.standard.bool(forKey: keyStreamPrefillReasoning)
        }
        set {
            UserDefaults.standard.set(newValue, forKey: keyStreamPrefillReasoning)
        }
    }

    var allowLan: Bool {
        get {
            return UserDefaults.standard.bool(forKey: keyAllowLan)
        }
        set {
            UserDefaults.standard.set(newValue, forKey: keyAllowLan)
        }
    }

    var keepOnTop: Bool {
        get {
            return UserDefaults.standard.bool(forKey: keyKeepOnTop)
        }
        set {
            UserDefaults.standard.set(newValue, forKey: keyKeepOnTop)
        }
    }

    var bindHost: String {
        return allowLan ? "0.0.0.0" : "127.0.0.1"
    }

    // UI elements in settings window
    var modelsDirField: NSTextField?
    var portField: NSTextField?
    var contextPopup: NSPopUpButton?
    var idleTimeoutField: NSTextField?
    var kvQuantPopup: NSPopUpButton?
    var prefillUbatchPopup: NSPopUpButton?
    var thinkingBudgetPopup: NSPopUpButton?
    var prefillReasoningCheckbox: NSButton?
    var allowLanCheckbox: NSButton?
    var statusLabel: NSTextField?
    var toggleServerButton: NSButton?

    // Log window UI
    var logWindow: NSWindow?
    var logTextView: NSTextView?
    var logTimer: Timer?
    var lastLogOffset: UInt64 = 0
    var autoScrollCheckbox: NSButton?
    var logKeepOnTopCheckbox: NSButton?
    var dashKeepOnTopCheckbox: NSButton?

    // Dashboard & Models window UI
    var dashboardWindow: NSWindow?
    var dashTimer: Timer?
    var dashModelLabel: NSTextField?
    var dashModeLabel: NSTextField?
    var dashSpeedLabel: NSTextField?
    var dashGpuBar: NSProgressIndicator?
    var dashGpuLabel: NSTextField?
    var dashRamBar: NSProgressIndicator?
    var dashRamLabel: NSTextField?
    var dashNvmeBar: NSProgressIndicator?
    var dashNvmeLabel: NSTextField?
    var dashCacheLabel: NSTextField?
    var dashUnloadBtn: NSButton?
    var modelsPopup: NSPopUpButton?
    var modelsListSummary: NSTextField?
    var pullField: NSTextField?
    var pullStatusLabel: NSTextField?
    var pullProgressBar: NSProgressIndicator?
    var profileCtxPopup: NSPopUpButton?
    var profileKvPopup: NSPopUpButton?
    var profileEffortPopup: NSPopUpButton?
    var profileStatusLabel: NSTextField?
    var loadedModelMenuSummary: String?
    var cachedModelsList: [[String: Any]] = []
    var cachedProfiles: [String: [String: Any]] = [:]

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.accessory) // Menu bar agent app (no Dock icon)

        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        if let button = statusItem.button {
            if #available(macOS 11.0, *) {
                button.image = NSImage(systemSymbolName: "bolt.circle.fill", accessibilityDescription: "Hypura")
            } else {
                button.title = "⚡H"
            }
        }

        ensureCliInstalled()
        startServer()
        buildMenu()
    }

    func applicationWillTerminate(_ notification: Notification) {
        stopServer()
    }

    func isCliInstalled() -> Bool {
        let symlink = "\(NSHomeDirectory())/.local/bin/hypura"
        return FileManager.default.fileExists(atPath: symlink)
    }

    func ensureCliInstalled() {
        let bundlePath = Bundle.main.bundlePath
        let binaryPath = "\(bundlePath)/Contents/MacOS/hypura-bin"
        guard FileManager.default.fileExists(atPath: binaryPath) else { return }

        let home = NSHomeDirectory()
        let localBin = "\(home)/.local/bin"
        let symlink = "\(localBin)/hypura"

        try? FileManager.default.createDirectory(atPath: localBin, withIntermediateDirectories: true)
        try? FileManager.default.removeItem(atPath: symlink)
        try? FileManager.default.createSymbolicLink(atPath: symlink, withDestinationPath: binaryPath)
    }

    func startServer() {
        stopServer()

        let bundlePath = Bundle.main.bundlePath
        var binaryPath = "\(bundlePath)/Contents/MacOS/hypura-bin"

        if !FileManager.default.fileExists(atPath: binaryPath) {
            binaryPath = "/Volumes/RealtekData/projects/hypura/target/release/hypura"
        }

        guard FileManager.default.fileExists(atPath: binaryPath) else {
            NSLog("Hypura binary not found at \(binaryPath)")
            return
        }

        let task = Process()
        task.executableURL = URL(fileURLWithPath: binaryPath)
        task.currentDirectoryURL = URL(fileURLWithPath: "/tmp")

        var args = [
            "serve",
            "--host", bindHost,
            "--port", "\(port)",
            "--context", "\(defaultContext)",
            "--idle-timeout", "\(idleTimeout)",
            "--kv-quant", kvQuant
        ]

        let fm = FileManager.default
        let activeModelsDir = modelsDir
        if fm.fileExists(atPath: "\(activeModelsDir)/manifests") {
            args += ["--ollama-models", activeModelsDir]
        } else {
            args += ["--models-dir", activeModelsDir]
            if let ollama = detectOllamaModelsDir() {
                args += ["--ollama-models", ollama]
            }
        }

        task.arguments = args
        var env = ProcessInfo.processInfo.environment
        env["HYPURA_STREAM_PREFILL_REASONING"] = streamPrefillReasoning ? "1" : "0"
        if prefillUbatch > 0 {
            env["HYPURA_PREFILL_UBATCH"] = "\(prefillUbatch)"
        } else {
            env.removeValue(forKey: "HYPURA_PREFILL_UBATCH")
        }
        if thinkingBudget != 0 {
            env["HYPURA_THINKING_BUDGET"] = "\(thinkingBudget)"
        } else {
            env.removeValue(forKey: "HYPURA_THINKING_BUDGET")
        }
        env["NO_COLOR"] = "1"
        task.environment = env

        let logPath = "/tmp/hypura.log"
        // Open with O_APPEND so in-place log truncation (Clear button) never detaches
        // the running server's stdout/stderr or creates sparse null-byte holes.
        let logFd = Darwin.open(logPath, O_WRONLY | O_CREAT | O_APPEND, 0o644)
        if logFd >= 0 {
            let logHandle = FileHandle(fileDescriptor: logFd, closeOnDealloc: true)
            task.standardOutput = logHandle
            task.standardError = logHandle
        }

        task.terminationHandler = { [weak self] _ in
            DispatchQueue.main.async {
                self?.updateStatusUI()
            }
        }

        do {
            try task.run()
            self.process = task
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.3) { [weak self] in
                self?.updateStatusUI()
            }
        } catch {
            NSLog("Hypura start error: \(error)")
        }
    }

    func killOrphanedServers() {
        let task = Process()
        task.executableURL = URL(fileURLWithPath: "/usr/bin/pkill")
        task.arguments = ["-9", "-f", "hypura-bin serve"]
        try? task.run()
        task.waitUntilExit()
    }

    func stopServer() {
        if let p = process {
            if p.isRunning {
                p.terminate()
                p.waitUntilExit()
            }
        }
        process = nil
        killOrphanedServers()
        updateStatusUI()
    }

    func restartServer() {
        stopServer()
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { [weak self] in
            self?.startServer()
        }
    }

    func updateStatusUI() {
        let isLocalRunning = process?.isRunning ?? false
        if isLocalRunning {
            self.applyStatusUI(running: true)
            return
        }

        // Fast probe localhost:port to check if an existing instance is responding
        guard let url = URL(string: "http://127.0.0.1:\(port)/api/tags") else {
            self.applyStatusUI(running: false)
            return
        }
        var req = URLRequest(url: url)
        req.timeoutInterval = 0.5
        URLSession.shared.dataTask(with: req) { [weak self] _, resp, _ in
            let isHttpRunning = (resp as? HTTPURLResponse)?.statusCode == 200
            DispatchQueue.main.async {
                self?.applyStatusUI(running: isHttpRunning)
            }
        }.resume()
    }

    func applyStatusUI(running: Bool) {
        let statusText = running ? "🟢 Running on \(bindHost):\(port)" : "🔴 Server Stopped"
        statusLabel?.stringValue = statusText
        toggleServerButton?.title = running ? "Stop Server" : "Start Server"
        buildMenu(running: running)
    }

    func buildMenu(running: Bool? = nil) {
        let menu = NSMenu()

        let titleItem = NSMenuItem(title: "Hypura Server", action: nil, keyEquivalent: "")
        titleItem.isEnabled = false
        menu.addItem(titleItem)

        let isRunning = running ?? (process?.isRunning ?? false)
        let statusText = isRunning ? "🟢 Running on \(bindHost):\(port)" : "🔴 Stopped"
        let statusItem = NSMenuItem(title: statusText, action: nil, keyEquivalent: "")
        statusItem.isEnabled = false
        menu.addItem(statusItem)

        if let summary = loadedModelMenuSummary, !summary.isEmpty {
            let modelMenuItem = NSMenuItem(title: summary, action: nil, keyEquivalent: "")
            modelMenuItem.isEnabled = false
            menu.addItem(modelMenuItem)
        }

        menu.addItem(NSMenuItem.separator())

        let dashItem = NSMenuItem(title: "Dashboard & Models...", action: #selector(openDashboardWindow), keyEquivalent: "d")
        dashItem.target = self
        menu.addItem(dashItem)

        let settingsItem = NSMenuItem(title: "Settings...", action: #selector(openSettings), keyEquivalent: ",")
        settingsItem.target = self
        menu.addItem(settingsItem)

        let copyUrlItem = NSMenuItem(title: "Copy Local URL (http://localhost:\(port))", action: #selector(copyUrl), keyEquivalent: "c")
        copyUrlItem.target = self
        menu.addItem(copyUrlItem)

        let modelsDirItem = NSMenuItem(title: "Open Models Directory...", action: #selector(openModelsDir), keyEquivalent: "m")
        modelsDirItem.target = self
        menu.addItem(modelsDirItem)

        menu.addItem(NSMenuItem.separator())

        if isCliInstalled() {
            let cliItem = NSMenuItem(title: "✓ CLI Installed (~/.local/bin/hypura)", action: #selector(installCliAction), keyEquivalent: "")
            cliItem.target = self
            menu.addItem(cliItem)
        } else {
            let cliItem = NSMenuItem(title: "Install CLI Command...", action: #selector(installCliAction), keyEquivalent: "i")
            cliItem.target = self
            menu.addItem(cliItem)
        }

        let logsItem = NSMenuItem(title: "Log Window...", action: #selector(openLogWindow), keyEquivalent: "l")
        logsItem.target = self
        menu.addItem(logsItem)

        menu.addItem(NSMenuItem.separator())

        let restartItem = NSMenuItem(title: "Restart Server", action: #selector(restartAction), keyEquivalent: "r")
        restartItem.target = self
        menu.addItem(restartItem)

        let quitItem = NSMenuItem(title: "Quit Hypura", action: #selector(quitAction), keyEquivalent: "q")
        quitItem.target = self
        menu.addItem(quitItem)

        self.statusItem.menu = menu
    }

    @objc func openSettings() {
        if let window = settingsWindow {
            modelsDirField?.stringValue = modelsDir
            portField?.stringValue = "\(port)"
            idleTimeoutField?.stringValue = "\(idleTimeout)"
            if let idx = Self.prefillUbatchOptions.firstIndex(where: { $0.value == prefillUbatch }) {
                prefillUbatchPopup?.selectItem(at: idx)
            } else {
                prefillUbatchPopup?.selectItem(at: 0)
            }
            if let idx = Self.thinkingBudgetOptions.firstIndex(where: { $0.value == thinkingBudget }) {
                thinkingBudgetPopup?.selectItem(at: idx)
            } else {
                thinkingBudgetPopup?.selectItem(at: 0)
            }
            prefillReasoningCheckbox?.state = streamPrefillReasoning ? .on : .off
            allowLanCheckbox?.state = allowLan ? .on : .off
            updateStatusUI()
            window.makeKeyAndOrderFront(nil)
            NSApp.activate(ignoringOtherApps: true)
            return
        }

        let window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 490, height: 466),
            styleMask: [.titled, .closable],
            backing: .buffered,
            defer: false
        )
        window.title = "Hypura Settings"
        window.center()
        window.isReleasedWhenClosed = false

        let contentView = NSView(frame: NSRect(x: 0, y: 0, width: 490, height: 466))

        // 1. Status label
        let isRunning = process?.isRunning ?? false
        let status = NSTextField(labelWithString: isRunning ? "🟢 Running on \(bindHost):\(port)" : "🔴 Server Stopped")
        status.frame = NSRect(x: 20, y: 421, width: 290, height: 24)
        status.font = NSFont.boldSystemFont(ofSize: 14)
        contentView.addSubview(status)
        self.statusLabel = status

        // Toggle Server Button
        let toggleBtn = NSButton(title: isRunning ? "Stop Server" : "Start Server", target: self, action: #selector(toggleServerAction))
        toggleBtn.frame = NSRect(x: 330, y: 418, width: 140, height: 28)
        toggleBtn.bezelStyle = .rounded
        contentView.addSubview(toggleBtn)
        self.toggleServerButton = toggleBtn

        // Separator
        let sep = NSBox(frame: NSRect(x: 20, y: 406, width: 450, height: 1))
        sep.boxType = .separator
        contentView.addSubview(sep)

        // 2. Models Folder
        let modelsLabel = NSTextField(labelWithString: "Models Directory:")
        modelsLabel.frame = NSRect(x: 20, y: 371, width: 140, height: 20)
        modelsLabel.alignment = .right
        contentView.addSubview(modelsLabel)

        let modelsField = NSTextField(frame: NSRect(x: 170, y: 369, width: 210, height: 24))
        modelsField.stringValue = modelsDir
        contentView.addSubview(modelsField)
        self.modelsDirField = modelsField

        let browseBtn = NSButton(title: "Browse...", target: self, action: #selector(browseFolderAction))
        browseBtn.frame = NSRect(x: 385, y: 367, width: 85, height: 28)
        browseBtn.bezelStyle = .rounded
        contentView.addSubview(browseBtn)

        // 3. Port
        let portLabel = NSTextField(labelWithString: "Server Port:")
        portLabel.frame = NSRect(x: 20, y: 331, width: 140, height: 20)
        portLabel.alignment = .right
        contentView.addSubview(portLabel)

        let pField = NSTextField(frame: NSRect(x: 170, y: 329, width: 100, height: 24))
        pField.stringValue = "\(port)"
        contentView.addSubview(pField)
        self.portField = pField

        // 4. Context Size
        let ctxLabel = NSTextField(labelWithString: "Context Size:")
        ctxLabel.frame = NSRect(x: 20, y: 291, width: 140, height: 20)
        ctxLabel.alignment = .right
        contentView.addSubview(ctxLabel)

        let ctxPopup = NSPopUpButton(frame: NSRect(x: 170, y: 289, width: 200, height: 26), pullsDown: false)
        ctxPopup.addItems(withTitles: Self.contextSizeOptions.map { $0.label })
        if let idx = Self.contextSizeOptions.firstIndex(where: { $0.value == defaultContext }) {
            ctxPopup.selectItem(at: idx)
        } else {
            ctxPopup.selectItem(at: Self.contextSizeOptions.firstIndex(where: { $0.value == 32768 }) ?? 0)
        }
        contentView.addSubview(ctxPopup)
        self.contextPopup = ctxPopup

        // 5. Idle Timeout
        let timeoutLabel = NSTextField(labelWithString: "Idle Timeout (sec):")
        timeoutLabel.frame = NSRect(x: 20, y: 251, width: 140, height: 20)
        timeoutLabel.alignment = .right
        contentView.addSubview(timeoutLabel)

        let tField = NSTextField(frame: NSRect(x: 170, y: 249, width: 100, height: 24))
        tField.stringValue = "\(idleTimeout)"
        contentView.addSubview(tField)
        self.idleTimeoutField = tField

        // 6. KV Quantization
        let kvLabel = NSTextField(labelWithString: "KV Cache Quant:")
        kvLabel.frame = NSRect(x: 20, y: 211, width: 140, height: 20)
        kvLabel.alignment = .right
        contentView.addSubview(kvLabel)

        let kvPopup = NSPopUpButton(frame: NSRect(x: 170, y: 209, width: 220, height: 26), pullsDown: false)
        kvPopup.addItems(withTitles: ["q8_0 (Recommended)", "q4_0 (Low Memory)", "f16 (Full Precision)"])
        switch kvQuant {
        case "q4_0": kvPopup.selectItem(at: 1)
        case "f16":  kvPopup.selectItem(at: 2)
        default:     kvPopup.selectItem(at: 0)
        }
        contentView.addSubview(kvPopup)
        self.kvQuantPopup = kvPopup

        // 7. Prefill Batch (ubatch)
        let ubatchLabel = NSTextField(labelWithString: "Prefill Batch:")
        ubatchLabel.frame = NSRect(x: 20, y: 171, width: 140, height: 20)
        ubatchLabel.alignment = .right
        contentView.addSubview(ubatchLabel)

        let ubatchPopup = NSPopUpButton(frame: NSRect(x: 170, y: 169, width: 280, height: 26), pullsDown: false)
        ubatchPopup.addItems(withTitles: Self.prefillUbatchOptions.map { $0.label })
        if let idx = Self.prefillUbatchOptions.firstIndex(where: { $0.value == prefillUbatch }) {
            ubatchPopup.selectItem(at: idx)
        } else {
            ubatchPopup.selectItem(at: 0)
        }
        contentView.addSubview(ubatchPopup)
        self.prefillUbatchPopup = ubatchPopup

        // 8. Thinking Budget Cap
        let thinkLabel = NSTextField(labelWithString: "Thinking Budget:")
        thinkLabel.frame = NSRect(x: 20, y: 131, width: 140, height: 20)
        thinkLabel.alignment = .right
        contentView.addSubview(thinkLabel)

        let thinkPopup = NSPopUpButton(frame: NSRect(x: 170, y: 129, width: 280, height: 26), pullsDown: false)
        thinkPopup.addItems(withTitles: Self.thinkingBudgetOptions.map { $0.label })
        if let idx = Self.thinkingBudgetOptions.firstIndex(where: { $0.value == thinkingBudget }) {
            thinkPopup.selectItem(at: idx)
        } else {
            thinkPopup.selectItem(at: 0)
        }
        contentView.addSubview(thinkPopup)
        self.thinkingBudgetPopup = thinkPopup

        // 7. Allow LAN access checkbox
        let lanCb = NSButton(checkboxWithTitle: "Allow LAN access (bind 0.0.0.0 instead of 127.0.0.1)", target: nil, action: nil)
        lanCb.frame = NSRect(x: 170, y: 92, width: 310, height: 22)
        lanCb.state = allowLan ? .on : .off
        contentView.addSubview(lanCb)
        self.allowLanCheckbox = lanCb

        // 8. Stream Prefill Progress checkbox
        let prefillCb = NSButton(checkboxWithTitle: "Stream prefill progress to client (reasoning_content)", target: nil, action: nil)
        prefillCb.frame = NSRect(x: 170, y: 63, width: 310, height: 22)
        prefillCb.state = streamPrefillReasoning ? .on : .off
        contentView.addSubview(prefillCb)
        self.prefillReasoningCheckbox = prefillCb

        // 7. Save & Restart Button
        let logBtn = NSButton(title: "Log Window...", target: self, action: #selector(openLogWindow))
        logBtn.frame = NSRect(x: 20, y: 15, width: 130, height: 32)
        logBtn.bezelStyle = .rounded
        contentView.addSubview(logBtn)

        let saveBtn = NSButton(title: "Save & Restart Server", target: self, action: #selector(saveSettingsAction))
        saveBtn.frame = NSRect(x: 270, y: 15, width: 190, height: 32)
        saveBtn.bezelStyle = .rounded
        saveBtn.keyEquivalent = "\r"
        contentView.addSubview(saveBtn)

        window.contentView = contentView
        self.settingsWindow = window

        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    @objc func browseFolderAction() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        panel.prompt = "Select Models Folder"

        if panel.runModal() == .OK, let url = panel.url {
            modelsDirField?.stringValue = url.path
        }
    }

    @objc func toggleServerAction() {
        if process?.isRunning == true {
            stopServer()
        } else {
            startServer()
        }
        updateStatusUI()
    }

    @objc func saveSettingsAction() {
        if let dir = modelsDirField?.stringValue, !dir.isEmpty {
            let expanded = NSString(string: dir.trimmingCharacters(in: .whitespacesAndNewlines)).expandingTildeInPath
            self.modelsDir = expanded
        }
        if let pStr = portField?.stringValue, let p = Int(pStr), p > 0 {
            self.port = p
        }
        if let ctxIdx = contextPopup?.indexOfSelectedItem,
           ctxIdx >= 0 && ctxIdx < Self.contextSizeOptions.count {
            self.defaultContext = Self.contextSizeOptions[ctxIdx].value
        }
        if let tStr = idleTimeoutField?.stringValue, let t = Int(tStr) {
            self.idleTimeout = t
        }
        if let kvIdx = kvQuantPopup?.indexOfSelectedItem {
            switch kvIdx {
            case 1: self.kvQuant = "q4_0"
            case 2: self.kvQuant = "f16"
            default: self.kvQuant = "q8_0"
            }
        }
        if let ubatchIdx = prefillUbatchPopup?.indexOfSelectedItem,
           ubatchIdx >= 0 && ubatchIdx < Self.prefillUbatchOptions.count {
            self.prefillUbatch = Self.prefillUbatchOptions[ubatchIdx].value
        }
        if let thinkIdx = thinkingBudgetPopup?.indexOfSelectedItem,
           thinkIdx >= 0 && thinkIdx < Self.thinkingBudgetOptions.count {
            self.thinkingBudget = Self.thinkingBudgetOptions[thinkIdx].value
        }
        if let cb = prefillReasoningCheckbox {
            self.streamPrefillReasoning = (cb.state == .on)
        }
        if let lanCb = allowLanCheckbox {
            self.allowLan = (lanCb.state == .on)
        }

        restartServer()
        settingsWindow?.close()
    }

    @objc func copyUrl() {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString("http://localhost:\(port)", forType: .string)
    }

    @objc func openModelsDir() {
        let url = URL(fileURLWithPath: modelsDir)
        NSWorkspace.shared.open(url)
    }

    @objc func installCliAction() {
        ensureCliInstalled()
        let alert = NSAlert()
        alert.messageText = "Hypura CLI"
        alert.informativeText = "Hypura CLI is installed at ~/.local/bin/hypura\n\nRun 'hypura --help' in your terminal.\nMake sure ~/.local/bin is in your PATH."
        alert.alertStyle = .informational
        alert.addButton(withTitle: "OK")
        alert.runModal()
        buildMenu()
    }

    @objc func openLogWindow() {
        if let window = logWindow {
            applyWindowFloatingState()
            refreshLogsFromDisk(initial: false)
            window.makeKeyAndOrderFront(nil)
            NSApp.activate(ignoringOtherApps: true)
            return
        }

        let window = NSWindow(
            contentRect: NSRect(x: 100, y: 100, width: 800, height: 500),
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered,
            defer: false
        )
        window.title = "Hypura Server Logs (Live Activity)"
        window.minSize = NSSize(width: 550, height: 350)
        window.center()
        window.isReleasedWhenClosed = false
        window.hidesOnDeactivate = false
        window.level = keepOnTop ? .floating : .normal

        let contentView = NSView(frame: NSRect(x: 0, y: 0, width: 800, height: 500))
        contentView.autoresizingMask = [.width, .height]

        // Top toolbar
        let toolbar = NSView(frame: NSRect(x: 0, y: 458, width: 800, height: 42))
        toolbar.autoresizingMask = [.width, .minYMargin]

        let titleLabel = NSTextField(labelWithString: "Server Activity (stdout & stderr):")
        titleLabel.frame = NSRect(x: 15, y: 12, width: 230, height: 18)
        titleLabel.font = NSFont.boldSystemFont(ofSize: 12)
        toolbar.addSubview(titleLabel)

        let clearBtn = NSButton(title: "Clear", target: self, action: #selector(clearLogsAction))
        clearBtn.frame = NSRect(x: 250, y: 7, width: 75, height: 26)
        clearBtn.bezelStyle = .rounded
        clearBtn.font = NSFont.systemFont(ofSize: 11)
        toolbar.addSubview(clearBtn)

        let copyBtn = NSButton(title: "Copy All", target: self, action: #selector(copyLogsAction))
        copyBtn.frame = NSRect(x: 330, y: 7, width: 85, height: 26)
        copyBtn.bezelStyle = .rounded
        copyBtn.font = NSFont.systemFont(ofSize: 11)
        toolbar.addSubview(copyBtn)

        let autoScrollBtn = NSButton(checkboxWithTitle: "Auto-scroll", target: self, action: #selector(toggleAutoScroll))
        autoScrollBtn.frame = NSRect(x: 425, y: 10, width: 95, height: 20)
        autoScrollBtn.state = .on
        autoScrollBtn.font = NSFont.systemFont(ofSize: 11)
        toolbar.addSubview(autoScrollBtn)
        self.autoScrollCheckbox = autoScrollBtn

        let logPinBtn = NSButton(checkboxWithTitle: "Keep on Top", target: self, action: #selector(toggleKeepOnTopAction(_:)))
        logPinBtn.frame = NSRect(x: 525, y: 10, width: 110, height: 20)
        logPinBtn.state = keepOnTop ? .on : .off
        logPinBtn.font = NSFont.systemFont(ofSize: 11)
        toolbar.addSubview(logPinBtn)
        self.logKeepOnTopCheckbox = logPinBtn

        let openFileBtn = NSButton(title: "Open in TextEdit...", target: self, action: #selector(viewLogsAction))
        openFileBtn.frame = NSRect(x: 650, y: 7, width: 135, height: 26)
        openFileBtn.bezelStyle = .rounded
        openFileBtn.font = NSFont.systemFont(ofSize: 11)
        openFileBtn.autoresizingMask = [.minXMargin]
        toolbar.addSubview(openFileBtn)

        let sep = NSBox(frame: NSRect(x: 0, y: 0, width: 800, height: 1))
        sep.boxType = .separator
        sep.autoresizingMask = [.width]
        toolbar.addSubview(sep)

        contentView.addSubview(toolbar)

        // ScrollView and TextView
        let scrollView = NSScrollView(frame: NSRect(x: 0, y: 0, width: 800, height: 458))
        scrollView.autoresizingMask = [.width, .height]
        scrollView.hasVerticalScroller = true
        scrollView.hasHorizontalScroller = true
        scrollView.borderType = .noBorder

        let textView = NSTextView(frame: NSRect(x: 0, y: 0, width: 800, height: 458))
        textView.autoresizingMask = [.width]
        textView.isEditable = false
        textView.isSelectable = true
        textView.backgroundColor = NSColor(calibratedRed: 0.10, green: 0.11, blue: 0.13, alpha: 1.0)
        textView.textColor = NSColor(calibratedRed: 0.88, green: 0.92, blue: 0.88, alpha: 1.0)
        textView.font = NSFont.monospacedSystemFont(ofSize: 11.5, weight: .regular)
        textView.textContainerInset = NSSize(width: 10, height: 10)

        scrollView.documentView = textView
        contentView.addSubview(scrollView)

        window.contentView = contentView
        self.logWindow = window
        self.logTextView = textView

        refreshLogsFromDisk(initial: true)
        startLogTimer()

        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    func stripAnsiCodes(_ input: String) -> String {
        return input.replacingOccurrences(
            of: "\u{001B}\\[[0-9;]*[A-Za-z]",
            with: "",
            options: .regularExpression
        )
    }

    func refreshLogsFromDisk(initial: Bool = false) {
        let path = "/tmp/hypura.log"
        let fm = FileManager.default
        if !fm.fileExists(atPath: path) {
            fm.createFile(atPath: path, contents: nil)
        }

        guard let attrs = try? fm.attributesOfItem(atPath: path),
              let size = attrs[.size] as? UInt64 else {
            return
        }

        if initial {
            if let handle = FileHandle(forReadingAtPath: path) {
                if size > 256 * 1024 {
                    handle.seek(toFileOffset: size - 256 * 1024)
                }
                let data = handle.readDataToEndOfFile()
                handle.closeFile()
                if let rawStr = String(data: data, encoding: .utf8) {
                    logTextView?.string = stripAnsiCodes(rawStr)
                    if autoScrollCheckbox?.state == .on {
                        logTextView?.scrollToEndOfDocument(nil)
                    }
                }
                lastLogOffset = size
            }
            return
        }

        if size > lastLogOffset {
            if let handle = FileHandle(forReadingAtPath: path) {
                handle.seek(toFileOffset: lastLogOffset)
                let data = handle.readDataToEndOfFile()
                handle.closeFile()
                lastLogOffset = size
                if let rawStr = String(data: data, encoding: .utf8), !rawStr.isEmpty {
                    let cleanStr = stripAnsiCodes(rawStr)
                    if let storage = logTextView?.textStorage {
                        let attrStr = NSAttributedString(
                            string: cleanStr,
                            attributes: [
                                .foregroundColor: NSColor(calibratedRed: 0.88, green: 0.92, blue: 0.88, alpha: 1.0),
                                .font: NSFont.monospacedSystemFont(ofSize: 11.5, weight: .regular)
                            ]
                        )
                        storage.append(attrStr)
                        if autoScrollCheckbox?.state == .on {
                            logTextView?.scrollToEndOfDocument(nil)
                        }
                    }
                }
            }
        } else if size < lastLogOffset {
            lastLogOffset = 0
            refreshLogsFromDisk(initial: true)
        }
    }

    func startLogTimer() {
        if logTimer != nil { return }
        logTimer = Timer.scheduledTimer(withTimeInterval: 0.5, repeats: true) { [weak self] _ in
            self?.refreshLogsFromDisk(initial: false)
        }
    }

    @objc func clearLogsAction() {
        let path = "/tmp/hypura.log"
        // Truncate in-place to preserve the file inode so the running hypura-bin
        // process (opened with O_APPEND) continues writing live logs into this file.
        if Darwin.truncate(path, 0) != 0 {
            if let handle = FileHandle(forWritingAtPath: path) {
                handle.truncateFile(atOffset: 0)
                handle.closeFile()
            }
        }
        lastLogOffset = 0
        logTextView?.string = ""
    }

    @objc func copyLogsAction() {
        let text = logTextView?.string ?? ""
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(text, forType: .string)
    }

    @objc func toggleAutoScroll() {
        if autoScrollCheckbox?.state == .on {
            logTextView?.scrollToEndOfDocument(nil)
        }
    }

    @objc func viewLogsAction() {
        let path = "/tmp/hypura.log"
        if !FileManager.default.fileExists(atPath: path) {
            FileManager.default.createFile(atPath: path, contents: nil)
        }
        NSWorkspace.shared.open(URL(fileURLWithPath: path))
    }

    func applyWindowFloatingState() {
        let lvl: NSWindow.Level = keepOnTop ? .floating : .normal
        dashboardWindow?.hidesOnDeactivate = false
        dashboardWindow?.level = lvl
        logWindow?.hidesOnDeactivate = false
        logWindow?.level = lvl
        dashKeepOnTopCheckbox?.state = keepOnTop ? .on : .off
        logKeepOnTopCheckbox?.state = keepOnTop ? .on : .off
    }

    @objc func toggleKeepOnTopAction(_ sender: NSButton) {
        self.keepOnTop = (sender.state == .on)
        applyWindowFloatingState()
    }

    @objc func openDashboardWindow() {
        if let window = dashboardWindow {
            applyWindowFloatingState()
            refreshDashboardStatus()
            refreshModelsAndProfiles()
            window.makeKeyAndOrderFront(nil)
            NSApp.activate(ignoringOtherApps: true)
            return
        }

        let window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 620, height: 470),
            styleMask: [.titled, .closable, .miniaturizable],
            backing: .buffered,
            defer: false
        )
        window.title = "Hypura Dashboard & Models"
        window.center()
        window.isReleasedWhenClosed = false
        window.hidesOnDeactivate = false
        window.level = keepOnTop ? .floating : .normal

        let tabView = NSTabView(frame: NSRect(x: 12, y: 12, width: 596, height: 446))

        // ===== TAB 1: LIVE DASHBOARD =====
        let dashTab = NSTabViewItem(identifier: "dashboard")
        dashTab.label = "Live Dashboard"
        let dv = NSView(frame: NSRect(x: 0, y: 0, width: 580, height: 400))

        let modelLbl = NSTextField(labelWithString: "Active Model: (none loaded)")
        modelLbl.frame = NSRect(x: 16, y: 356, width: 410, height: 24)
        modelLbl.font = NSFont.boldSystemFont(ofSize: 15)
        dv.addSubview(modelLbl)
        self.dashModelLabel = modelLbl

        let unloadBtn = NSButton(title: "Unload Model", target: self, action: #selector(unloadModelAction))
        unloadBtn.frame = NSRect(x: 440, y: 353, width: 124, height: 28)
        unloadBtn.bezelStyle = .rounded
        dv.addSubview(unloadBtn)
        self.dashUnloadBtn = unloadBtn

        let modeLbl = NSTextField(labelWithString: "Architecture: —   |   Mode: —   |   Context: —")
        modeLbl.frame = NSRect(x: 16, y: 328, width: 548, height: 20)
        modeLbl.textColor = .secondaryLabelColor
        dv.addSubview(modeLbl)
        self.dashModeLabel = modeLbl

        let speedLbl = NSTextField(labelWithString: "Generation: — tok/s    |    Prefill: — tok/s")
        speedLbl.frame = NSRect(x: 16, y: 292, width: 548, height: 24)
        speedLbl.font = NSFont.monospacedSystemFont(ofSize: 13.5, weight: .semibold)
        dv.addSubview(speedLbl)
        self.dashSpeedLabel = speedLbl

        let sep1 = NSBox(frame: NSRect(x: 16, y: 278, width: 548, height: 1))
        sep1.boxType = .separator
        dv.addSubview(sep1)

        // Memory tier bars (GPU / RAM / NVMe)
        let tierHeader = NSTextField(labelWithString: "Tiered Memory Placement")
        tierHeader.frame = NSRect(x: 16, y: 248, width: 300, height: 20)
        tierHeader.font = NSFont.boldSystemFont(ofSize: 12.5)
        dv.addSubview(tierHeader)

        let gpuLbl = NSTextField(labelWithString: "GPU (Metal): 0.0 GB")
        gpuLbl.frame = NSRect(x: 16, y: 222, width: 548, height: 18)
        dv.addSubview(gpuLbl)
        self.dashGpuLabel = gpuLbl

        let gpuBar = NSProgressIndicator(frame: NSRect(x: 16, y: 202, width: 548, height: 16))
        gpuBar.isIndeterminate = false
        gpuBar.minValue = 0
        gpuBar.maxValue = 100
        dv.addSubview(gpuBar)
        self.dashGpuBar = gpuBar

        let ramLbl = NSTextField(labelWithString: "RAM / Lazy PLE: 0.0 GB")
        ramLbl.frame = NSRect(x: 16, y: 174, width: 548, height: 18)
        dv.addSubview(ramLbl)
        self.dashRamLabel = ramLbl

        let ramBar = NSProgressIndicator(frame: NSRect(x: 16, y: 154, width: 548, height: 16))
        ramBar.isIndeterminate = false
        ramBar.minValue = 0
        ramBar.maxValue = 100
        dv.addSubview(ramBar)
        self.dashRamBar = ramBar

        let nvmeLbl = NSTextField(labelWithString: "NVMe Streamed: 0.0 GB")
        nvmeLbl.frame = NSRect(x: 16, y: 126, width: 548, height: 18)
        dv.addSubview(nvmeLbl)
        self.dashNvmeLabel = nvmeLbl

        let nvmeBar = NSProgressIndicator(frame: NSRect(x: 16, y: 106, width: 548, height: 16))
        nvmeBar.isIndeterminate = false
        nvmeBar.minValue = 0
        nvmeBar.maxValue = 100
        dv.addSubview(nvmeBar)
        self.dashNvmeBar = nvmeBar

        let sep2 = NSBox(frame: NSRect(x: 16, y: 90, width: 548, height: 1))
        sep2.boxType = .separator
        dv.addSubview(sep2)

        let cacheLbl = NSTextField(labelWithString: "Expert Cache Hit Rate: —    |    Disk KV Prefix Cache: 0 entries (0 MB)")
        cacheLbl.frame = NSRect(x: 16, y: 56, width: 548, height: 22)
        cacheLbl.font = NSFont.monospacedSystemFont(ofSize: 11.5, weight: .regular)
        dv.addSubview(cacheLbl)
        self.dashCacheLabel = cacheLbl

        let refreshBtn = NSButton(title: "Refresh Now", target: self, action: #selector(refreshDashboardAction))
        refreshBtn.frame = NSRect(x: 16, y: 14, width: 120, height: 28)
        refreshBtn.bezelStyle = .rounded
        dv.addSubview(refreshBtn)

        let dashPinBtn = NSButton(checkboxWithTitle: "Keep on Top", target: self, action: #selector(toggleKeepOnTopAction(_:)))
        dashPinBtn.frame = NSRect(x: 156, y: 17, width: 140, height: 22)
        dashPinBtn.state = keepOnTop ? .on : .off
        dv.addSubview(dashPinBtn)
        self.dashKeepOnTopCheckbox = dashPinBtn

        let logBtn = NSButton(title: "Open Live Logs...", target: self, action: #selector(openLogWindow))
        logBtn.frame = NSRect(x: 424, y: 14, width: 140, height: 28)
        logBtn.bezelStyle = .rounded
        dv.addSubview(logBtn)

        dashTab.view = dv
        tabView.addTabViewItem(dashTab)

        // ===== TAB 2: MODELS & PER-MODEL PROFILES =====
        let modelsTab = NSTabViewItem(identifier: "models")
        modelsTab.label = "Models & Profiles"
        let mv = NSView(frame: NSRect(x: 0, y: 0, width: 580, height: 400))

        let pullTitle = NSTextField(labelWithString: "Pull Model (Ollama registry or HuggingFace owner/repo:quant)")
        pullTitle.frame = NSRect(x: 16, y: 364, width: 548, height: 18)
        pullTitle.font = NSFont.boldSystemFont(ofSize: 12.5)
        mv.addSubview(pullTitle)

        let pField = NSTextField(frame: NSRect(x: 16, y: 332, width: 430, height: 24))
        pField.placeholderString = "e.g. gemma4:26b or unsloth/Qwen4-35B-A3B-GGUF:Q4_K_M"
        mv.addSubview(pField)
        self.pullField = pField

        let pullBtn = NSButton(title: "Pull Model", target: self, action: #selector(pullModelAction))
        pullBtn.frame = NSRect(x: 454, y: 330, width: 110, height: 28)
        pullBtn.bezelStyle = .rounded
        mv.addSubview(pullBtn)

        let pBar = NSProgressIndicator(frame: NSRect(x: 16, y: 310, width: 548, height: 14))
        pBar.isIndeterminate = false
        pBar.minValue = 0
        pBar.maxValue = 100
        mv.addSubview(pBar)
        self.pullProgressBar = pBar

        let pStatus = NSTextField(labelWithString: "Ready to pull models.")
        pStatus.frame = NSRect(x: 16, y: 288, width: 548, height: 18)
        pStatus.textColor = .secondaryLabelColor
        pStatus.font = NSFont.systemFont(ofSize: 11.5)
        mv.addSubview(pStatus)
        self.pullStatusLabel = pStatus

        let sep3 = NSBox(frame: NSRect(x: 16, y: 274, width: 548, height: 1))
        sep3.boxType = .separator
        mv.addSubview(sep3)

        let profTitle = NSTextField(labelWithString: "Installed Models & Per-Model Profile (~/.hypura/profiles.json)")
        profTitle.frame = NSRect(x: 16, y: 246, width: 548, height: 18)
        profTitle.font = NSFont.boldSystemFont(ofSize: 12.5)
        mv.addSubview(profTitle)

        let mPopup = NSPopUpButton(frame: NSRect(x: 16, y: 212, width: 410, height: 26), pullsDown: false)
        mPopup.target = self
        mPopup.action = #selector(modelSelectionChanged)
        mv.addSubview(mPopup)
        self.modelsPopup = mPopup

        let delBtn = NSButton(title: "Delete Model", target: self, action: #selector(deleteSelectedModelAction))
        delBtn.frame = NSRect(x: 434, y: 211, width: 130, height: 28)
        delBtn.bezelStyle = .rounded
        mv.addSubview(delBtn)

        let mSummary = NSTextField(labelWithString: "Select a model to view or customize defaults.")
        mSummary.frame = NSRect(x: 16, y: 186, width: 548, height: 18)
        mSummary.textColor = .secondaryLabelColor
        mSummary.font = NSFont.systemFont(ofSize: 11.5)
        mv.addSubview(mSummary)
        self.modelsListSummary = mSummary

        // Profile fields
        let pCtxLbl = NSTextField(labelWithString: "Context Size:")
        pCtxLbl.frame = NSRect(x: 16, y: 146, width: 130, height: 20)
        pCtxLbl.alignment = .right
        mv.addSubview(pCtxLbl)

        let pCtxPop = NSPopUpButton(frame: NSRect(x: 154, y: 144, width: 200, height: 26), pullsDown: false)
        pCtxPop.addItems(withTitles: ["Server Default"] + Self.contextSizeOptions.map { $0.label })
        mv.addSubview(pCtxPop)
        self.profileCtxPopup = pCtxPop

        let pKvLbl = NSTextField(labelWithString: "KV Quant:")
        pKvLbl.frame = NSRect(x: 16, y: 110, width: 130, height: 20)
        pKvLbl.alignment = .right
        mv.addSubview(pKvLbl)

        let pKvPop = NSPopUpButton(frame: NSRect(x: 154, y: 108, width: 200, height: 26), pullsDown: false)
        pKvPop.addItems(withTitles: ["Server Default", "q8_0", "q4_0", "f16"])
        mv.addSubview(pKvPop)
        self.profileKvPopup = pKvPop

        let pEffLbl = NSTextField(labelWithString: "Reasoning Effort:")
        pEffLbl.frame = NSRect(x: 16, y: 74, width: 130, height: 20)
        pEffLbl.alignment = .right
        mv.addSubview(pEffLbl)

        let pEffPop = NSPopUpButton(frame: NSRect(x: 154, y: 72, width: 200, height: 26), pullsDown: false)
        pEffPop.addItems(withTitles: ["Model Default", "off", "low", "medium", "high"])
        mv.addSubview(pEffPop)
        self.profileEffortPopup = pEffPop

        let saveProfBtn = NSButton(title: "Save Profile", target: self, action: #selector(saveProfileAction))
        saveProfBtn.frame = NSRect(x: 154, y: 26, width: 130, height: 30)
        saveProfBtn.bezelStyle = .rounded
        mv.addSubview(saveProfBtn)

        let refreshModelsBtn = NSButton(title: "Refresh List", target: self, action: #selector(refreshModelsAction))
        refreshModelsBtn.frame = NSRect(x: 294, y: 26, width: 120, height: 30)
        refreshModelsBtn.bezelStyle = .rounded
        mv.addSubview(refreshModelsBtn)

        let profStat = NSTextField(labelWithString: "")
        profStat.frame = NSRect(x: 424, y: 31, width: 145, height: 18)
        profStat.textColor = .secondaryLabelColor
        profStat.font = NSFont.systemFont(ofSize: 11.5)
        mv.addSubview(profStat)
        self.profileStatusLabel = profStat

        modelsTab.view = mv
        tabView.addTabViewItem(modelsTab)

        window.contentView?.addSubview(tabView)
        self.dashboardWindow = window

        refreshDashboardStatus()
        refreshModelsAndProfiles()
        startDashboardTimer()

        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    func startDashboardTimer() {
        if dashTimer != nil { return }
        dashTimer = Timer.scheduledTimer(withTimeInterval: 2.0, repeats: true) { [weak self] _ in
            guard let self = self, self.dashboardWindow?.isVisible == true else { return }
            self.refreshDashboardStatus()
        }
    }

    @objc func refreshDashboardAction() {
        refreshDashboardStatus()
    }

    @objc func refreshModelsAction() {
        refreshModelsAndProfiles()
    }

    func refreshDashboardStatus() {
        guard let url = URL(string: "http://127.0.0.1:\(port)/api/hypura/status") else { return }
        var req = URLRequest(url: url)
        req.timeoutInterval = 1.5
        URLSession.shared.dataTask(with: req) { [weak self] data, _, _ in
            guard let self = self,
                  let data = data,
                  let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return }
            DispatchQueue.main.async {
                let model = json["loaded_model"] as? String
                let arch = json["architecture"] as? String ?? "—"
                let mode = json["inference_mode"] as? String ?? "—"
                let ctx = json["context_size"] as? Int ?? 0
                let layers = json["n_gpu_layers"] as? Int ?? 0
                let gpuB = (json["gpu_bytes"] as? NSNumber)?.doubleValue ?? 0
                let ramB = (json["ram_bytes"] as? NSNumber)?.doubleValue ?? 0
                let nvmeB = (json["nvme_bytes"] as? NSNumber)?.doubleValue ?? 0
                let tps = (json["last_tok_per_sec"] as? NSNumber)?.doubleValue ?? 0
                let ptps = (json["last_prefill_tok_per_sec"] as? NSNumber)?.doubleValue ?? 0
                let hitRate = (json["expert_cache_hit_rate"] as? NSNumber)?.doubleValue
                let kvEntries = json["disk_kv_entries"] as? Int ?? 0
                let kvBytes = (json["disk_kv_bytes"] as? NSNumber)?.doubleValue ?? 0
                let visionOn = json["vision_enabled"] as? Bool ?? false

                if let m = model {
                    self.dashModelLabel?.stringValue = "Active Model: \(m)"
                    let visTag = visionOn ? "  |  Vision: ON" : ""
                    self.dashModeLabel?.stringValue = "Arch: \(arch)  |  Mode: \(mode)  |  Ctx: \(ctx)  |  GPU Layers: \(layers)\(visTag)"
                    self.dashUnloadBtn?.isEnabled = true
                    self.loadedModelMenuSummary = String(format: "Model: %@ (%.1f tok/s)", m, tps)
                } else {
                    self.dashModelLabel?.stringValue = "Active Model: (idle — none loaded)"
                    self.dashModeLabel?.stringValue = "Ready on port \(self.port)  |  Default Context: \(ctx)"
                    self.dashUnloadBtn?.isEnabled = false
                    self.loadedModelMenuSummary = nil
                }

                let tpsStr = tps > 0 ? String(format: "%.1f tok/s", tps) : "— tok/s"
                let ptpsStr = ptps > 0 ? String(format: "%.1f tok/s", ptps) : "— tok/s"
                if let prefill = json["prefill_progress"] as? [String: Any],
                   let proc = prefill["processed_tokens"] as? Int,
                   let tot = prefill["total_tokens"] as? Int,
                   tot > 0 {
                    let pct = (prefill["percent"] as? NSNumber)?.doubleValue ?? 0
                    let rate = (prefill["tok_per_sec"] as? NSNumber)?.doubleValue ?? 0
                    let eta = Int(((prefill["eta_secs"] as? NSNumber)?.doubleValue ?? 0).rounded())
                    let etaStr = eta >= 60 ? "\(eta / 60)m \(eta % 60)s" : "\(eta)s"
                    self.dashSpeedLabel?.stringValue = String(format: "⏳ Prefilling: %d/%d (%.0f%%)  •  %.1f tok/s  •  ETA %@", proc, tot, pct, rate, etaStr)
                } else {
                    self.dashSpeedLabel?.stringValue = "Generation: \(tpsStr)    |    Prefill: \(ptpsStr)"
                }

                let totalB = max(gpuB + ramB + nvmeB, 1.0)
                let gb = 1024.0 * 1024.0 * 1024.0
                self.dashGpuLabel?.stringValue = String(format: "GPU (Metal): %.2f GB (%.0f%%)", gpuB / gb, gpuB * 100.0 / totalB)
                self.dashGpuBar?.doubleValue = gpuB * 100.0 / totalB
                self.dashRamLabel?.stringValue = String(format: "RAM / Lazy PLE: %.2f GB (%.0f%%)", ramB / gb, ramB * 100.0 / totalB)
                self.dashRamBar?.doubleValue = ramB * 100.0 / totalB
                self.dashNvmeLabel?.stringValue = String(format: "NVMe Streamed: %.2f GB (%.0f%%)", nvmeB / gb, nvmeB * 100.0 / totalB)
                self.dashNvmeBar?.doubleValue = nvmeB * 100.0 / totalB

                let hitStr = hitRate.map { String(format: "%.1f%%", $0 * 100.0) } ?? "—"
                let kvMb = kvBytes / (1024.0 * 1024.0)
                self.dashCacheLabel?.stringValue = String(format: "Expert Cache Hit Rate: %@    |    Disk KV Cache: %d entries (%.1f MB)", hitStr, kvEntries, kvMb)
            }
        }.resume()
    }

    @objc func unloadModelAction() {
        guard let url = URL(string: "http://127.0.0.1:\(port)/api/hypura/unload") else { return }
        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        URLSession.shared.dataTask(with: req) { [weak self] _, _, _ in
            DispatchQueue.main.async {
                self?.refreshDashboardStatus()
            }
        }.resume()
    }

    func refreshModelsAndProfiles() {
        guard let tagsUrl = URL(string: "http://127.0.0.1:\(port)/api/tags"),
              let profUrl = URL(string: "http://127.0.0.1:\(port)/api/hypura/profiles") else { return }

        URLSession.shared.dataTask(with: profUrl) { [weak self] data, _, _ in
            if let data = data,
               let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
               let profs = json["profiles"] as? [String: [String: Any]] {
                DispatchQueue.main.async {
                    self?.cachedProfiles = profs
                    self?.applySelectedModelProfileUI()
                }
            }
        }.resume()

        URLSession.shared.dataTask(with: tagsUrl) { [weak self] data, _, _ in
            guard let self = self,
                  let data = data,
                  let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let models = json["models"] as? [[String: Any]] else { return }
            DispatchQueue.main.async {
                self.cachedModelsList = models
                let prev = self.modelsPopup?.titleOfSelectedItem
                self.modelsPopup?.removeAllItems()
                for m in models {
                    if let name = m["name"] as? String {
                        self.modelsPopup?.addItem(withTitle: name)
                    }
                }
                if let prev = prev, self.modelsPopup?.indexOfItem(withTitle: prev) != -1 {
                    self.modelsPopup?.selectItem(withTitle: prev)
                }
                self.applySelectedModelProfileUI()
            }
        }.resume()
    }

    @objc func modelSelectionChanged() {
        applySelectedModelProfileUI()
    }

    func applySelectedModelProfileUI() {
        guard let name = modelsPopup?.titleOfSelectedItem else { return }
        if let entry = cachedModelsList.first(where: { ($0["name"] as? String) == name }) {
            let sizeB = (entry["size"] as? NSNumber)?.doubleValue ?? 0
            let details = entry["details"] as? [String: Any]
            let fam = details?["family"] as? String ?? "gguf"
            let quant = details?["quantization_level"] as? String ?? ""
            let params = details?["parameter_size"] as? String ?? ""
            modelsListSummary?.stringValue = String(format: "%.1f GB  •  %@ %@  •  %@", sizeB / 1e9, fam, params, quant)
        }
        let prof = cachedProfiles[name]
        let ctx = prof?["context_size"] as? Int
        if let ctx = ctx, let idx = Self.contextSizeOptions.firstIndex(where: { $0.value == ctx }) {
            profileCtxPopup?.selectItem(at: idx + 1)
        } else {
            profileCtxPopup?.selectItem(at: 0)
        }
        let kv = (prof?["kv_quant"] as? String)?.lowercased()
        switch kv {
        case "q8_0": profileKvPopup?.selectItem(at: 1)
        case "q4_0": profileKvPopup?.selectItem(at: 2)
        case "f16":  profileKvPopup?.selectItem(at: 3)
        default:     profileKvPopup?.selectItem(at: 0)
        }
        let eff = (prof?["reasoning_effort"] as? String)?.lowercased()
        switch eff {
        case "off":    profileEffortPopup?.selectItem(at: 1)
        case "low":    profileEffortPopup?.selectItem(at: 2)
        case "medium": profileEffortPopup?.selectItem(at: 3)
        case "high":   profileEffortPopup?.selectItem(at: 4)
        default:       profileEffortPopup?.selectItem(at: 0)
        }
    }

    @objc func saveProfileAction() {
        guard let name = modelsPopup?.titleOfSelectedItem, !name.isEmpty,
              let url = URL(string: "http://127.0.0.1:\(port)/api/hypura/profiles") else { return }

        var payload: [String: Any] = ["model": name]
        let ctxIdx = profileCtxPopup?.indexOfSelectedItem ?? 0
        if ctxIdx > 0 && (ctxIdx - 1) < Self.contextSizeOptions.count {
            payload["context_size"] = Self.contextSizeOptions[ctxIdx - 1].value
        }
        switch profileKvPopup?.indexOfSelectedItem ?? 0 {
        case 1: payload["kv_quant"] = "q8_0"
        case 2: payload["kv_quant"] = "q4_0"
        case 3: payload["kv_quant"] = "f16"
        default: break
        }
        switch profileEffortPopup?.indexOfSelectedItem ?? 0 {
        case 1: payload["reasoning_effort"] = "off"
        case 2: payload["reasoning_effort"] = "low"
        case 3: payload["reasoning_effort"] = "medium"
        case 4: payload["reasoning_effort"] = "high"
        default: break
        }

        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = try? JSONSerialization.data(withJSONObject: payload)

        URLSession.shared.dataTask(with: req) { [weak self] _, resp, _ in
            let ok = (resp as? HTTPURLResponse)?.statusCode == 200
            DispatchQueue.main.async {
                self?.profileStatusLabel?.stringValue = ok ? "✓ Saved" : "Save failed"
                self?.refreshModelsAndProfiles()
            }
        }.resume()
    }

    @objc func deleteSelectedModelAction() {
        guard let name = modelsPopup?.titleOfSelectedItem, !name.isEmpty else { return }
        let alert = NSAlert()
        alert.messageText = "Delete Model '\(name)'?"
        alert.informativeText = "This will remove the local model file from disk."
        alert.alertStyle = .warning
        alert.addButton(withTitle: "Delete")
        alert.addButton(withTitle: "Cancel")
        if alert.runModal() != .alertFirstButtonReturn { return }

        guard let url = URL(string: "http://127.0.0.1:\(port)/api/delete") else { return }
        var req = URLRequest(url: url)
        req.httpMethod = "DELETE"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = try? JSONSerialization.data(withJSONObject: ["name": name])
        URLSession.shared.dataTask(with: req) { [weak self] _, _, _ in
            DispatchQueue.main.async {
                self?.refreshModelsAndProfiles()
            }
        }.resume()
    }

    @objc func pullModelAction() {
        guard let modelSpec = pullField?.stringValue.trimmingCharacters(in: .whitespacesAndNewlines),
              !modelSpec.isEmpty,
              let url = URL(string: "http://127.0.0.1:\(port)/api/pull") else { return }

        pullStatusLabel?.stringValue = "Pulling \(modelSpec)..."
        pullProgressBar?.isIndeterminate = true
        pullProgressBar?.startAnimation(nil)

        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.timeoutInterval = 3600
        req.httpBody = try? JSONSerialization.data(withJSONObject: ["name": modelSpec, "stream": false])

        URLSession.shared.dataTask(with: req) { [weak self] data, resp, err in
            DispatchQueue.main.async {
                self?.pullProgressBar?.stopAnimation(nil)
                self?.pullProgressBar?.isIndeterminate = false
                if let err = err {
                    self?.pullStatusLabel?.stringValue = "Pull error: \(err.localizedDescription)"
                    return
                }
                let code = (resp as? HTTPURLResponse)?.statusCode ?? 0
                if code == 200 {
                    self?.pullProgressBar?.doubleValue = 100
                    self?.pullStatusLabel?.stringValue = "✓ Pulled \(modelSpec)"
                    self?.refreshModelsAndProfiles()
                } else {
                    let body = data.flatMap { String(data: $0, encoding: .utf8) } ?? "HTTP \(code)"
                    self?.pullStatusLabel?.stringValue = "Pull failed: \(body.prefix(120))"
                }
            }
        }.resume()
    }

    @objc func restartAction() {
        restartServer()
    }

    @objc func quitAction() {
        stopServer()
        NSApp.terminate(nil)
    }
}

let app = NSApplication.shared
let delegate = AppDelegate()
app.delegate = delegate
app.run()
