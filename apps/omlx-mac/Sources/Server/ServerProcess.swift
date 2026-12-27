// Lifecycle owner for the `omlx serve` child process.
//
// State machine
//   stopped ─start()→ starting ─/health 200→ running ─/health fail×3→ unresponsive
//                       │                       │ ↑                       │
//                       │                       │ └─/health or status OK──┘
//                       │                       │
//                       │                       └─process exit → auto-restart
//                       └─process exit during startup → auto-restart
//
//   stop()  : * → stopping → SIGTERM → wait ≤10s → SIGKILL → stopped
//   forceRestart() : * → SIGKILL → start()
//   crashes : auto-restart with 5s/10s/20s backoff, max 3 attempts, counter
//             resets after 60s of stable .running
//   attach  : start() finds a HEALTHY oMLX already serving the port (e.g. the
//             Homebrew service) → .attached — no child process, health loop
//             watches the external owner, and explicit Stop/Restart route
//             through `brew services` when launchd owns the PID.
//
// Spawn invocation:
//   <python> -m omlx.cli serve --base-path <base> --port <port>
//   stdout+stderr → ~/Library/Application Support/oMLX/logs/server.log
//   PATH = parent + Homebrew prefixes
//
// Dev override: OMLX_DEV_SERVER_SCRIPT spawns <python> <script> --port …
// instead, used by Scripts/dev_server.py to exercise the spawn path without
// the full omlx stack.
//
// State changes posted via NotificationCenter so MenubarController and (in
// PR 6) the AppView shell can react without owning the lifecycle.

import Foundation
import AppKit
import Darwin
import IOKit

struct AutoRestartBudget {
    let maxAttempts: Int
    let stableThreshold: TimeInterval

    private(set) var attempts = 0
    private(set) var healthySince: Date?

    mutating func recordHealthy(at date: Date) {
        if healthySince == nil {
            healthySince = date
        }
        if attempts > 0,
           let since = healthySince,
           date.timeIntervalSince(since) >= stableThreshold {
            attempts = 0
            healthySince = date
        }
    }

    mutating func consumeRestart(at date: Date) -> Int? {
        if let since = healthySince,
           date.timeIntervalSince(since) >= stableThreshold {
            attempts = 0
        }
        healthySince = nil

        guard attempts < maxAttempts else { return nil }
        attempts += 1
        return attempts
    }

    mutating func reset() {
        attempts = 0
        healthySince = nil
    }
}

// @unchecked Sendable: state mutations either happen on the main thread
// (start, stop, force restart, callbacks dispatched via main) or inside
// the @MainActor health-check Task. Process termination handler bounces
// to main before touching state.
final class ServerProcess: @unchecked Sendable {
    enum State: Equatable, Sendable {
        case stopped
        case starting
        case running(pid: Int32)
        case attached(pid: Int32?)
        case stopping
        case unresponsive(pid: Int32)
        case failed(message: String)

        var isRunningLike: Bool {
            switch self {
            case .running, .attached, .unresponsive: return true
            default:                                 return false
            }
        }
    }

    enum StartResult: Sendable {
        case started
        case alreadyRunning
        case portConflict(PortConflict)
    }

    enum StartError: Error, LocalizedError, CustomStringConvertible {
        case spawnFailed(String)
        case invalidPort

        var description: String {
            switch self {
            case .spawnFailed(let m): return "Spawn failed: \(m)"
            case .invalidPort: return "Port must be a number between 1 and 65535."
            }
        }

        var errorDescription: String? { description }
    }

    static let stateDidChangeNotification = Notification.Name("OMLXServerProcessStateDidChange")
    static let portConflictNotification   = Notification.Name("OMLXServerPortConflict")

    // Inputs

    private(set) var bindAddress: String
    /// The connectable host — normalises `0.0.0.0` → `127.0.0.1` because
    /// `0.0.0.0` is a bind wildcard, not a connectable address.
    var host: String {
        AppConfig.connectableHost(for: bindAddress, tlsEnabled: tlsEnabled)
    }
    private(set) var tlsEnabled: Bool
    private(set) var port: Int
    private(set) var basePath: URL
    private let runtime: PythonRuntime
    private var resolver: PortConflictResolver

    /// Apply a new host/port/basePath. Only legal while the server is
    /// stopped — won't take effect until the next `start()`. Caller is
    /// responsible for stopping first; we throw if asked to mutate a live
    /// process so a stale resolver / spawn args can never reach a running
    /// uvicorn.
    enum ReconfigureError: Error { case serverIsLive }
    func reconfigure(
        bindAddress: String? = nil, tlsEnabled: Bool? = nil, port: Int? = nil, basePath: URL? = nil
    ) throws {
        switch state {
        case .running, .attached, .starting, .stopping, .unresponsive:
            throw ReconfigureError.serverIsLive
        case .stopped, .failed:
            break
        }
        if let bindAddress { self.bindAddress = bindAddress }
        if let tlsEnabled { self.tlsEnabled = tlsEnabled }
        if let port { self.port = port }
        if let basePath { self.basePath = basePath }
        self.resolver = PortConflictResolver(host: self.host, port: self.port)
    }

    // Tunables (mirror server_manager.py)

    private let healthCheckInterval: TimeInterval = 5
    private let maxHealthFailures = 3
    private let auxiliaryHealthFreshness: TimeInterval = 15
    private let stopGraceSeconds: TimeInterval = 10

    // State

    private(set) var state: State = .stopped
    private var process: Process?
    private(set) var startupNoticeURL: URL?
    private var logHandle: FileHandle?
    private var healthTask: Task<Void, Never>?
    private var consecutiveFailures = 0
    private var autoRestartBudget = AutoRestartBudget(
        maxAttempts: 3,
        stableThreshold: 60
    )
    private var lastAuxiliaryHealthyAt: Date?
    private var expectingExit       = false   // set by stop()/forceRestart() so terminationHandler doesn't trigger auto-restart
    private var attachedExternally  = false   // true while attached to a server we didn't spawn
    private var attachedOwnerPID: pid_t?
    private let logURL: URL
    private var adoptedPID: Int32?

    init(
        runtime: PythonRuntime,
        bindAddress: String = "127.0.0.1",
        tlsEnabled: Bool = false,
        port: Int = 8000,
        basePath: URL = ServerProcess.defaultBasePath()
    ) {
        self.runtime  = runtime
        self.bindAddress = bindAddress
        self.tlsEnabled = tlsEnabled
        self.port     = port
        self.basePath = basePath
        self.logURL   = ServerProcess.defaultLogURL()
        self.resolver = PortConflictResolver(
            host: AppConfig.connectableHost(for: bindAddress, tlsEnabled: tlsEnabled),
            port: port
        )
    }

    // MARK: - Public surface

    var isRunning: Bool {
        if case .running = state { return true }
        if case .attached = state { return true }
        if case .unresponsive = state { return true }
        return process?.isRunning == true
    }

    var pid: Int32? { process?.processIdentifier ?? attachedOwnerPID ?? adoptedPID }
    var serverLogURL: URL { logURL }

    @discardableResult
    func adoptExternal(_ conflict: PortConflict) -> Bool {
        guard conflict.isOMLX, let pid = conflict.pid else { return false }
        switch state {
        case .running, .attached, .starting, .stopping, .unresponsive:
            return false
        default:
            break
        }
        // Same path as start()'s attach, so Stop/Restart reach a Homebrew
        // owner through `brew services` instead of a kill launchd undoes.
        lastAuxiliaryHealthyAt = nil
        attachExternal(pid: pid)
        return true
    }

    /// Start the server. Returns .started on success, .alreadyRunning if
    /// already up, or .portConflict if the port is busy. Throws on invalid
    /// persisted settings or spawn failure.
    @discardableResult
    func start() throws -> StartResult {
        switch state {
        case .running, .attached, .starting, .unresponsive:
            return .alreadyRunning
        default:
            break
        }

        // Web settings may have changed since the previous child was launched.
        let saved = try AppConfig.readSettings(basePath: basePath.path)
        let env = ProcessInfo.processInfo.environment
        let nextHost = savedBindAddress(saved)
        let nextPort = env["OMLX_PORT"].flatMap(Int.init) ?? saved.port ?? port
        guard (1...65535).contains(nextPort) else {
            throw StartError.invalidPort
        }
        try reconfigure(bindAddress: nextHost, tlsEnabled: saved.tlsEnabled ?? false, port: nextPort)

        // Sync probe — fast enough on local connect refused.
        if resolver.isPortInUseSync() {
            let conflict = resolver.conflictSync()
            // A healthy oMLX already owns the port (e.g. the Homebrew
            // service): attach to it instead of fighting over the bind.
            if conflict.isOMLX {
                attachExternal(pid: conflict.pid)
                return .alreadyRunning
            }
            update(.failed(message: "Port \(port) in use" +
                           (conflict.isOMLX ? " (oMLX server already running)" : "")))
            postPortConflict(conflict)
            return .portConflict(conflict)
        }

        try doStart()
        return .started
    }

    private func savedBindAddress(_ saved: AppConfig.ServerSettingsSlice) -> String {
        ProcessInfo.processInfo.environment["OMLX_HOST"].flatMap { $0.isEmpty ? nil : $0 }
            ?? saved.bindAddress ?? bindAddress
    }

    /// Graceful stop: SIGTERM → wait ≤ stopGraceSeconds → SIGKILL.
    /// When attached to an external server, `stopAttachedExternal: false`
    /// only detaches (used by app termination so quitting the app never
    /// kills a server it doesn't own); the default stops the owner —
    /// via `brew services` when launchd would resurrect a plain kill.
    func stop(timeout: TimeInterval? = nil, stopAttachedExternal: Bool = true) async {
        guard isRunning || state == .starting else { return }

        if isAttachedToExternal {
            guard stopAttachedExternal else {
                cancelHealthLoop()
                attachedExternally = false
                attachedOwnerPID = nil
                update(.stopped)
                return
            }
            update(.stopping)
            cancelHealthLoop()
            let ownerPID = attachedOwnerPID ?? resolver.conflictSync().pid
            let stopped = await stopExternalOwner(pid: ownerPID)
            attachedExternally = false
            attachedOwnerPID = nil
            if stopped {
                update(.stopped)
            } else {
                let conflict = resolver.conflictSync()
                update(.failed(message: "Could not stop external oMLX on port \(port)"))
                postPortConflict(conflict)
            }
            return
        }

        update(.stopping)
        expectingExit = true
        cancelHealthLoop()

        let timeout = timeout ?? stopGraceSeconds
        if let proc = process, proc.isRunning {
            kill(proc.processIdentifier, SIGTERM)

            let deadline = Date().addingTimeInterval(timeout)
            while proc.isRunning && Date() < deadline {
                try? await Task.sleep(for: .milliseconds(100))
            }
            if proc.isRunning {
                kill(proc.processIdentifier, SIGKILL)
                try? await Task.sleep(for: .seconds(0.5))
            }
        } else if let externalPID = adoptedPID {
            _ = await resolver.killExternal(externalPID, timeout: timeout)
            removeLeftoverGPUPowerCap(serverPID: externalPID)
        }

        // terminationHandler updates state to .stopped; force in case it
        // didn't fire yet.
        if state != .stopped {
            update(.stopped)
        }
        expectingExit = false
        process = nil
        adoptedPID = nil
        lastAuxiliaryHealthyAt = nil
        closeLog()
    }

    /// Force-restart: SIGKILL the child without waiting, reset counters,
    /// then start() fresh. When attached, stops the external owner first
    /// and then spawns our own server on the freed port.
    @discardableResult
    func forceRestart() async throws -> StartResult {
        if isAttachedToExternal {
            update(.stopping)
            cancelHealthLoop()
            let ownerPID = attachedOwnerPID ?? resolver.conflictSync().pid
            let stopped = await stopExternalOwner(pid: ownerPID)
            attachedExternally = false
            attachedOwnerPID = nil
            autoRestartBudget.reset()
            consecutiveFailures = 0
            update(.stopped)
            guard stopped else {
                let conflict = resolver.conflictSync()
                update(.failed(message: "Could not restart external oMLX on port \(port)"))
                postPortConflict(conflict)
                return .portConflict(conflict)
            }
            return try start()
        }

        expectingExit = true
        cancelHealthLoop()
        if let proc = process, proc.isRunning {
            kill(proc.processIdentifier, SIGKILL)
            let deadline = Date().addingTimeInterval(2)
            while proc.isRunning && Date() < deadline {
                try? await Task.sleep(for: .milliseconds(50))
            }
        } else if let externalPID = adoptedPID {
            _ = await resolver.killExternal(externalPID, timeout: 2)
            removeLeftoverGPUPowerCap(serverPID: externalPID)
        }
        process = nil
        adoptedPID = nil
        closeLog()
        autoRestartBudget.reset()
        consecutiveFailures = 0
        lastAuxiliaryHealthyAt = nil
        expectingExit = false
        update(.stopped)
        return try start()
    }

    /// Called by lightweight menubar status polling when the server answers
    /// `/api/status`. Under heavy generation load this keeps the UI from
    /// declaring the managed process unresponsive solely because `/health`
    /// was delayed.
    @MainActor
    func recordAuxiliaryHealthSuccess(at date: Date = Date()) {
        if attachedExternally {
            lastAuxiliaryHealthyAt = date
            autoRestartBudget.recordHealthy(at: date)
            consecutiveFailures = 0
            if case .unresponsive(let pid) = state {
                update(.attached(pid: attachedOwnerPID ?? pid))
            }
            return
        }
        // A recent response from an exited child is not evidence of a live server.
        let livePID: Int32?
        if let process, process.isRunning {
            livePID = process.processIdentifier
        } else if let externalPID = adoptedPID, kill(externalPID, 0) == 0 {
            livePID = externalPID
        } else {
            livePID = nil
        }
        guard let livePID else { return }
        lastAuxiliaryHealthyAt = date
        autoRestartBudget.recordHealthy(at: date)
        consecutiveFailures = 0
        switch state {
        case .starting, .unresponsive:
            update(.running(pid: livePID))
        default:
            break
        }
    }

    /// Synchronous SIGTERM-then-SIGKILL of the child, used by signal
    /// handlers (which can't await). Returns when the kernel reports
    /// the PID as gone or after `timeout` seconds.
    func reapSync(timeout: TimeInterval = 5) {
        guard let proc = process, proc.isRunning else { return }
        let pid = proc.processIdentifier
        kill(pid, SIGTERM)
        let deadline = Date().addingTimeInterval(timeout)
        while Date() < deadline, kill(pid, 0) == 0 {
            usleep(100_000)                     // 100 ms
        }
        if kill(pid, 0) == 0 { kill(pid, SIGKILL) }
        // The app is quitting, so the async exit handler may never run.
        removeLeftoverGPUPowerCap(serverPID: pid)
    }

    // MARK: - Internal — spawn

    private func doStart() throws {
        attachedExternally = false
        attachedOwnerPID = nil
        try ensureDir(basePath)
        try ensureDir(logURL.deletingLastPathComponent())
        consecutiveFailures = 0
        lastAuxiliaryHealthyAt = nil

        ServerLogRotation.rotateIfNeeded(at: logURL)

        if !FileManager.default.fileExists(atPath: logURL.path) {
            FileManager.default.createFile(atPath: logURL.path, contents: nil)
        }
        let handle = try FileHandle(forWritingTo: logURL)
        try handle.seekToEnd()
        logHandle = handle

        let proc = Process()
        proc.executableURL = runtime.executable
        proc.arguments = makeArguments()
        // A per-launch notice keeps Python migration and the native alert in sync.
        var environment = runtime.makeEnvironment()
        let noticeURL = prepareStartupNotice()
        environment["OMLX_STARTUP_NOTICE_PATH"] = noticeURL.path
        proc.environment = environment
        proc.standardOutput = handle
        proc.standardError  = handle
        proc.terminationHandler = { [weak self] term in
            DispatchQueue.main.async {
                self?.handleProcessExit(code: term.terminationStatus, pid: term.processIdentifier)
            }
        }

        update(.starting)
        do {
            try proc.run()
        } catch {
            closeLog()
            update(.failed(message: "spawn failed: \(error.localizedDescription)"))
            throw StartError.spawnFailed(error.localizedDescription)
        }
        process = proc
        startHealthCheckLoop()
    }

    private func handleProcessExit(code: Int32, pid: Int32) {
        cancelHealthLoop()
        lastAuxiliaryHealthyAt = nil
        let wasExpectingExit = expectingExit
        expectingExit = false
        attachedExternally = false
        attachedOwnerPID = nil
        process = nil
        closeLog()
        removeLeftoverGPUPowerCap(serverPID: pid)
        Task { @MainActor [weak self] in self?.presentStartupNotice() }

        if wasExpectingExit {
            update(.stopped)
            return
        }

        switch state {
        case .starting:
            tryAutoRestart(reason: "Server exited with code \(code) during startup")
        case .running, .unresponsive:
            tryAutoRestart(reason: "Server exited with code \(code)")
        default:
            // Unexpected — log and stop.
            update(.stopped)
        }
    }

    /// A killed server cannot remove its system-wide GPU power cap. While a
    /// cap is set the server keeps this marker with its PID
    /// (omlx/utils/gpu_power.py); a marker from another server is left alone.
    private func removeLeftoverGPUPowerCap(serverPID: Int32) {
        let marker = basePath.appendingPathComponent("gpu_power_cap.active")
        guard let owner = try? String(contentsOf: marker, encoding: .utf8),
              Int32(owner.trimmingCharacters(in: .whitespacesAndNewlines)) == serverPID
        else { return }
        let service = IOServiceGetMatchingService(
            kIOMainPortDefault, IOServiceMatching("AGXAccelerator"))
        guard service != 0 else { return }
        defer { IOObjectRelease(service) }
        let uncap: [String: Any] = ["SetMaxGPUAbsolutePower": true, "AbsoluteTarget": -1000]
        if IORegistryEntrySetCFProperties(service, uncap as CFDictionary) == KERN_SUCCESS {
            try? FileManager.default.removeItem(at: marker)
        }
    }

    private func tryAutoRestart(reason: String) {
        guard let attempt = autoRestartBudget.consumeRestart(at: Date()) else {
            update(.failed(
                message: "\(reason). Auto-restart failed after " +
                         "\(autoRestartBudget.maxAttempts) attempts."
            ))
            return
        }

        consecutiveFailures = 0
        lastAuxiliaryHealthyAt = nil
        let backoff = TimeInterval(5 * (1 << (attempt - 1)))   // 5, 10, 20s

        NSLog(
            "oMLX: auto-restart \(attempt)/\(autoRestartBudget.maxAttempts) " +
            "in \(Int(backoff))s — \(reason)"
        )
        update(.starting)

        Task { @MainActor [weak self] in
            try? await Task.sleep(for: .seconds(backoff))
            guard let self else { return }
            // If the user (or stop) intervened during backoff, abort.
            guard case .starting = self.state, self.process == nil else { return }

            do {
                self.update(.stopped)
                try self.start()
            } catch {
                self.update(.failed(message: "Auto-restart failed: \(error)"))
            }
        }
    }

    // MARK: - Internal — health check

    func prepareStartupNotice() -> URL {
        if let previous = startupNoticeURL {
            try? FileManager.default.removeItem(at: previous)
        }
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("omlx-startup-\(UUID().uuidString).txt")
        startupNoticeURL = url
        return url
    }

    @MainActor
    func consumeStartupNotice() -> String? {
        guard let url = startupNoticeURL,
              let message = try? String(contentsOf: url, encoding: .utf8) else { return nil }
        try? FileManager.default.removeItem(at: url)
        startupNoticeURL = nil
        if let saved = try? AppConfig.readSettings(basePath: basePath.path) {
            bindAddress = savedBindAddress(saved)
        }
        resolver = PortConflictResolver(host: host, port: port)
        NotificationCenter.default.post(name: Self.stateDidChangeNotification, object: self)
        return message
    }

    @MainActor
    private func presentStartupNotice() {
        guard let message = consumeStartupNotice() else { return }
        NSApp.activate(ignoringOtherApps: true)
        let alert = NSAlert()
        alert.alertStyle = .warning
        alert.messageText = "oMLX changed a setting at startup"
        alert.informativeText = message
        alert.addButton(withTitle: "OK")
        alert.window.level = .floating
        alert.runModal()
    }

    private func startHealthCheckLoop() {
        cancelHealthLoop()
        healthTask = Task { @MainActor [weak self] in
            while !Task.isCancelled {
                guard let self else { return }
                await self.tickHealth()
                try? await Task.sleep(for: .seconds(self.healthCheckInterval))
            }
        }
    }

    private func cancelHealthLoop() {
        healthTask?.cancel()
        healthTask = nil
    }

    @MainActor
    private func tickHealth() async {
        switch state {
        case .starting, .running, .attached, .unresponsive:
            break
        default:
            return
        }

        presentStartupNotice()
        // .starting also covers restart backoff, when no child exists yet.
        let probedProcess = process
        let probedAdoptedPID = adoptedPID
        let activePID: Int32
        if let probedProcess {
            guard probedProcess.isRunning else { return }
            activePID = probedProcess.processIdentifier
        } else if let probedAdoptedPID {
            guard kill(probedAdoptedPID, 0) == 0 else {
                adoptedPID = nil
                cancelHealthLoop()
                update(.stopped)
                return
            }
            activePID = probedAdoptedPID
        } else {
            return
        }
        let probe = await resolver.probeHealth()
        // The child or adopted external server may have exited or been replaced while the probe was pending.
        guard !Task.isCancelled else { return }
        if let probedProcess {
            guard process === probedProcess, probedProcess.isRunning else { return }
        } else if let probedAdoptedPID {
            guard process == nil, adoptedPID == probedAdoptedPID else { return }
            guard kill(probedAdoptedPID, 0) == 0 else {
                adoptedPID = nil
                cancelHealthLoop()
                update(.stopped)
                return
            }
        }
        let now = Date()
        switch state {
        case .starting:
            if probe.ok || hasRecentAuxiliaryHealth(now: now) {
                markHealthy(pid: activePID, at: now)
            } else {
                logHealthProbeFailure(probe, failures: consecutiveFailures, suppressed: false)
            }
        case .attached(let pid):
            if probe.ok {
                consecutiveFailures = 0
                autoRestartBudget.recordHealthy(at: now)
                attachedOwnerPID = pid ?? attachedOwnerPID
            } else if hasRecentAuxiliaryHealth(now: now) {
                logHealthProbeFailure(probe, failures: consecutiveFailures, suppressed: true)
                consecutiveFailures = 0
                autoRestartBudget.recordHealthy(at: now)
                attachedOwnerPID = pid ?? attachedOwnerPID
            } else {
                consecutiveFailures += 1
                logHealthProbeFailure(probe, failures: consecutiveFailures, suppressed: false)
                if consecutiveFailures >= maxHealthFailures {
                    update(.unresponsive(pid: attachedOwnerPID ?? pid ?? 0))
                }
            }
        case .running(let pid), .unresponsive(let pid):
            if probe.ok {
                markHealthy(pid: pid, at: now)
            } else if hasRecentAuxiliaryHealth(now: now) {
                logHealthProbeFailure(probe, failures: consecutiveFailures, suppressed: true)
                markHealthy(pid: pid, at: now)
            } else {
                consecutiveFailures += 1
                logHealthProbeFailure(probe, failures: consecutiveFailures, suppressed: false)
                if consecutiveFailures >= maxHealthFailures,
                   case .running = state {
                    update(.unresponsive(pid: pid))
                }
            }
        default:
            return
        }
    }

    @MainActor
    private func markHealthy(pid: Int32, at date: Date) {
        consecutiveFailures = 0
        autoRestartBudget.recordHealthy(at: date)
        switch state {
        case .starting:
            update(.running(pid: pid))
        case .unresponsive:
            if attachedExternally {
                update(.attached(pid: attachedOwnerPID ?? pid))
            } else {
                update(.running(pid: pid))
            }
        default:
            break
        }
    }

    private func hasRecentAuxiliaryHealth(now: Date) -> Bool {
        guard let lastAuxiliaryHealthyAt else { return false }
        return now.timeIntervalSince(lastAuxiliaryHealthyAt) <= auxiliaryHealthFreshness
    }

    private func logHealthProbeFailure(
        _ result: HealthProbeResult,
        failures: Int,
        suppressed: Bool
    ) {
        let status = result.statusCode.map(String.init) ?? "none"
        let error = result.errorDescription ?? "none"
        NSLog(
            "oMLX: health probe failed url=\(result.url) latency_ms=\(result.latencyMs) status=\(status) error=\(error) failures=\(failures) suppressed_by_recent_status=\(suppressed)"
        )
    }

    // MARK: - Internal — helpers

    private func makeArguments() -> [String] {
        let env = ProcessInfo.processInfo.environment
        if let dev = env["OMLX_DEV_SERVER_SCRIPT"], !dev.isEmpty {
            return [dev, "--host", bindAddress, "--port", String(port)]
        }
        return [
            "-m", "omlx.cli", "serve",
            "--base-path", basePath.path,
            "--port", String(port),
        ]
    }

    // MARK: - Internal — attach to an external server

    /// Adopt a healthy oMLX server we didn't spawn (e.g. the Homebrew
    /// service): no child process, no log handle, just the health loop
    /// watching the port so the UI keeps a live state.
    private func attachExternal(pid: pid_t?) {
        process = nil
        closeLog()
        expectingExit = false
        attachedExternally = true
        attachedOwnerPID = pid
        consecutiveFailures = 0
        autoRestartBudget.reset()
        autoRestartBudget.recordHealthy(at: Date())
        update(.attached(pid: pid))
        startHealthCheckLoop()
    }

    private var isAttachedToExternal: Bool {
        process == nil && attachedExternally
    }

    /// Stop the server we attached to. A Homebrew-owned oMLX is stopped via
    /// `brew services stop` because the formula runs with keep_alive — a
    /// plain SIGKILL would be resurrected by launchd. Anything else gets
    /// SIGTERM → SIGKILL, and success is judged by the port going free.
    private func stopExternalOwner(pid: pid_t?) async -> Bool {
        if let pid, isHomebrewOMLXOwner(pid: pid) {
            if await runBrewServices(action: "stop"),
               await waitUntilPortFree(timeout: 12) {
                return true
            }
        }

        if let pid {
            _ = await resolver.killExternal(pid, timeout: 8)
        }
        return await waitUntilPortFree(timeout: 8)
    }

    private func waitUntilPortFree(timeout: TimeInterval) async -> Bool {
        let deadline = Date().addingTimeInterval(timeout)
        while Date() < deadline {
            if !resolver.isPortInUseSync() { return true }
            try? await Task.sleep(for: .milliseconds(200))
        }
        return !resolver.isPortInUseSync()
    }

    private func isHomebrewOMLXOwner(pid: pid_t) -> Bool {
        guard let command = commandLine(for: pid) else { return false }
        return command.contains("/opt/homebrew/")
            && (command.contains("/omlx")
                || command.contains("omlx.cli")
                || command.contains("omlx serve"))
    }

    private func commandLine(for pid: pid_t) -> String? {
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/bin/ps")
        proc.arguments = ["-p", String(pid), "-o", "command="]
        let pipe = Pipe()
        proc.standardOutput = pipe
        proc.standardError = Pipe()
        do {
            try proc.run()
        } catch {
            return nil
        }
        proc.waitUntilExit()
        guard proc.terminationStatus == 0 else { return nil }
        let data = (try? pipe.fileHandleForReading.readToEnd()) ?? Data()
        return String(data: data, encoding: .utf8)?
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private func runBrewServices(action: String) async -> Bool {
        let candidates = [
            "/opt/homebrew/bin/brew",
            "/usr/local/bin/brew",
        ]
        guard let brew = candidates.first(where: {
            FileManager.default.isExecutableFile(atPath: $0)
        }) else { return false }

        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: brew)
        proc.arguments = ["services", action, "jason5545/omlx/omlx"]
        proc.standardOutput = Pipe()
        proc.standardError = Pipe()
        do {
            try proc.run()
        } catch {
            return false
        }

        let deadline = Date().addingTimeInterval(15)
        while proc.isRunning && Date() < deadline {
            try? await Task.sleep(for: .milliseconds(200))
        }
        if proc.isRunning {
            proc.terminate()
            return false
        }
        return proc.terminationStatus == 0
    }

    private func update(_ next: State) {
        guard state != next else { return }
        state = next
        // Observers (MenubarController.serverStateChanged, AppServices) are
        // `@MainActor`. We can be called from the cooperative executor pool
        // (via `await stop()` / `await forceRestart()` / `tickHealth`), so a
        // direct synchronous post trips Swift 6's actor-isolation check and
        // crashes the parent — see crash report 2026-05-09. Hop to main.
        let note = Self.stateDidChangeNotification
        if Thread.isMainThread {
            NotificationCenter.default.post(name: note, object: self)
        } else {
            DispatchQueue.main.async { [weak self] in
                guard let self else { return }
                NotificationCenter.default.post(name: note, object: self)
            }
        }
    }

    private func postPortConflict(_ conflict: PortConflict) {
        let note = Self.portConflictNotification
        if Thread.isMainThread {
            NotificationCenter.default.post(name: note, object: self, userInfo: ["conflict": conflict])
        } else {
            DispatchQueue.main.async { [weak self] in
                guard let self else { return }
                NotificationCenter.default.post(name: note, object: self, userInfo: ["conflict": conflict])
            }
        }
    }

    private func ensureDir(_ url: URL) throws {
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
    }

    private func closeLog() {
        try? logHandle?.close()
        logHandle = nil
    }

    static func defaultBasePath() -> URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".omlx", isDirectory: true)
    }

    static func defaultLogURL() -> URL {
        AppConfig.appSupportURL().appendingPathComponent("logs/server.log")
    }
}

// MARK: - Startup log rotation

enum ServerLogRotation {
    static let archiveLimit = 7

    private static let stampRegex = try! NSRegularExpression(
        pattern: "^[0-9]{4}-[0-9]{2}-[0-9]{2}-[0-9]{6}$"
    )

    static func rotateIfNeeded(at logURL: URL) {
        do {
            let fm = FileManager.default
            let size = (try? fm.attributesOfItem(atPath: logURL.path))?[.size] as? Int ?? 0
            guard size > 0 else { return }

            let dir = logURL.deletingLastPathComponent()
            let prefix = logURL.lastPathComponent + "."
            let formatter = DateFormatter()
            formatter.locale = Locale(identifier: "en_US_POSIX")
            formatter.dateFormat = "yyyy-MM-dd-HHmmss"
            try fm.moveItem(
                at: logURL,
                to: dir.appendingPathComponent(prefix + formatter.string(from: Date()))
            )

            let archives = try fm.contentsOfDirectory(atPath: dir.path)
                .filter { name in
                    guard name.hasPrefix(prefix) else { return false }
                    let stamp = String(name.dropFirst(prefix.count))
                    return stampRegex.firstMatch(
                        in: stamp, range: NSRange(stamp.startIndex..., in: stamp)
                    ) != nil
                }
                .sorted()
            for stale in archives.prefix(max(0, archives.count - archiveLimit)) {
                try fm.removeItem(atPath: dir.appendingPathComponent(stale).path)
            }
        } catch {
            NSLog("oMLX: server log rotation failed — \(error.localizedDescription)")
        }
    }
}

// MARK: - Port conflict payload

struct PortConflict: Sendable, Equatable {
    let pid: pid_t?
    let isOMLX: Bool
}
