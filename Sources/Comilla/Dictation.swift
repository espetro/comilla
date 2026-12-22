import AppKit
import AVFoundation
import Carbon.HIToolbox
import Observation

enum SetupStep {
    case camera, typing, repair, practice

    static func first(camera: AVAuthorizationStatus, typing: Bool) -> Self? {
        guard camera == .authorized else { return .camera }
        return typing ? nil : .typing
    }
}

@Observable
final class Dictation {
    enum Phase: Equatable {
        case idle, waiting, starting, recording, reading, inserted, review, problem(String)

        var active: Bool { self == .starting || self == .recording || self == .reading }
    }

    let languages: [Language]
    var language: Language {
        didSet {
            UserDefaults.standard.set(language.rawValue, forKey: "language")
            phrases = Phrases(language)
        }
    }
    private(set) var phrases: Phrases
    enum Sheet: String, Identifiable {
        case phrases, settings
        var id: String { rawValue }
    }
    var sheet: Sheet?
    var canConfigure: Bool { !languages.isEmpty && setup == nil && !phase.active && sheet == nil }

    func show(_ sheet: Sheet) {
        guard canConfigure else { return }
        openWindow()
        self.sheet = sheet
    }

    let history: History
    /// The local profile built from the history. It stays empty, and the
    /// decoder stays stock, unless the user allows learning.
    let personalization: Personalization

    init(
        languages: [Language] = ModelFiles().languages,
        history: History = History(),
        defaults: UserDefaults = .standard
    ) {
        self.languages = languages
        self.history = history
        personalization = Personalization(history: history)
        self.defaults = defaults
        let preferred = defaults.string(forKey: "language")
        let selected = languages.first { $0.rawValue == preferred } ?? languages.first ?? .english
        language = selected
        phrases = Phrases(selected)
        let (primary, secondary) = KeyStroke.resolved(
            primary: KeyStroke.load(from: defaults, key: KeyStroke.primaryPreference),
            secondary: KeyStroke.load(from: defaults, key: KeyStroke.secondaryPreference)
        )
        shortcuts = [Shortcut(.primary, stroke: primary), Shortcut(.secondary, stroke: secondary)]
    }

    func save(_ list: Phrases) {
        list.save()
        phrases = list
    }

    private(set) var phase = Phase.idle {
        didSet { if phase != oldValue { changed() } }
    }
    private(set) var preview: CGImage?
    private(set) var seconds = 0
    private(set) var hasAccess = AXIsProcessTrusted()
    private(set) var cameraAccess = AVCaptureDevice.authorizationStatus(for: .video)
    var cameraBlocked: Bool { cameraAccess == .restricted || cameraAccess == .denied }
    var setup: SetupStep?
    let shortcuts: [Shortcut]
    var activeShortcuts: [Shortcut] { shortcuts.filter(\.isRegistered) }
    var shortcutHint: String { activeShortcuts.map(\.label).joined(separator: " or ") }
    @ObservationIgnored private let defaults: UserDefaults
    private(set) var transcript = ""
    private(set) var draft = ""
    private(set) var pending = ""
    /// Held words as the model produced them. Review edits `pending` only.
    private var originalHeld = ""
    private(set) var destination: String?
    private(set) var previewOnly = false
    /// True while untyped words are waiting for insert or discard.
    var holdingForInsert: Bool { !originalHeld.isEmpty }
    var pendingInsertable: Bool {
        !pending.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }
    var chooseField: () -> Void = {}
    var changed: () -> Void = {}
    var openWindow: () -> Void = {}

    @ObservationIgnored private let camera = Camera()
    @ObservationIgnored private var work: Task<Void, Never>?
    @ObservationIgnored private var timer: Task<Void, Never>?
    @ObservationIgnored private var accessCheck: Task<Void, Never>?
    @ObservationIgnored private var recognizer: Recognizer?
    @ObservationIgnored private var target: TextTarget?
    /// Both stay nil unless history was on when the dictation started.
    @ObservationIgnored private var log: DictationLog?
    @ObservationIgnored private var held: History.Entry?
    @ObservationIgnored private var lastPreview = -Double.infinity
    @ObservationIgnored private var lastFrame = ContinuousClock.now
    @ObservationIgnored private var lastFace = ContinuousClock.now

    var words: Int { transcript.split(whereSeparator: \.isWhitespace).count }

    var wordCount: String { words == 1 ? "1 word" : "\(words) words" }

    var status: String {
        switch phase {
        case .idle: "Type with your lips"
        case .waiting: "Choose a text field"
        case .starting: "Starting camera…"
        case .recording:
            if preview == nil { "Face the camera" }
            else if previewOnly { "Preview" }
            else if let destination { "Typing in \(destination)" }
            else { "Recording" }
        case .reading: "Finishing…"
        case .inserted: "Typed \(wordCount)"
        case .review: "Ready to insert"
        case .problem(let message): message
        }
    }

    func prepareSetup(defaults: UserDefaults = .standard) {
        refreshAccess()
        if !defaults.bool(forKey: "completedSetup") {
            setup = SetupStep.first(camera: cameraAccess, typing: hasAccess)
        }
    }

    func showSetup(_ step: SetupStep) {
        guard !phase.active else { return }
        refreshAccess()
        setup = step
        openWindow()
    }

    func finishSetup(defaults: UserDefaults = .standard) {
        setup = nil
        defaults.set(true, forKey: "completedSetup")
    }

    func refreshAccess() {
        updateAccess(camera: AVCaptureDevice.authorizationStatus(for: .video), typing: AXIsProcessTrusted())
    }

    func updateAccess(camera: AVAuthorizationStatus, typing: Bool) {
        let gainedTyping = !hasAccess && typing
        let gainedCamera = cameraAccess != .authorized && camera == .authorized
        hasAccess = typing
        cameraAccess = camera
        let next = SetupStep.first(camera: camera, typing: typing) ?? .practice
        if setup == .practice || (setup == .camera && gainedCamera) {
            setup = next
        } else if (setup == .typing || setup == .repair) && gainedTyping {
            setup = pending.isEmpty && !holdingForInsert ? next : nil
        }
        if gainedTyping && (!pending.isEmpty || holdingForInsert) { changed() }
    }

    @discardableResult
    func requestCamera() async -> Bool {
        let allowed = await AVCaptureDevice.requestAccess(for: .video)
        refreshAccess()
        return allowed
    }

    func setShortcut(_ shortcut: Shortcut, enabled: Bool) {
        if enabled {
            try? shortcut.register { [weak self] in self?.toggle() }
        } else {
            shortcut.unregister()
        }
        defaults.set(!enabled, forKey: shortcut.slot.offKey)
    }

    @discardableResult
    func assign(_ stroke: KeyStroke, to shortcut: Shortcut) -> KeyStroke.Validation {
        let other = shortcuts.first { $0.slot != shortcut.slot }
        let result = stroke.validated(against: other?.stroke)
        guard result == .ok else { return result }
        let enabled = shortcut.isRegistered || shortcut.conflict
        shortcut.stroke = stroke
        stroke.save(to: defaults, key: shortcut.slot.preferenceKey)
        if enabled { setShortcut(shortcut, enabled: true) }
        return .ok
    }

    func restoreDefaultShortcuts() {
        let enabled = Dictionary(uniqueKeysWithValues: shortcuts.map { ($0.slot, $0.isRegistered || $0.conflict) })
        for shortcut in shortcuts {
            shortcut.stroke = shortcut.slot.defaultStroke
            shortcut.slot.defaultStroke.save(to: defaults, key: shortcut.slot.preferenceKey)
        }
        for shortcut in shortcuts where enabled[shortcut.slot] == true {
            setShortcut(shortcut, enabled: true)
        }
    }

    func toggle() {
        guard sheet == nil else { return }
        switch phase {
        case .starting: cancel()
        case .recording: stop()
        case .reading: break
        default: start()
        }
    }

    func primaryAction(fromMenuBar: Bool = false) -> (title: String, icon: String?, perform: () -> Void) {
        switch phase {
        case .starting: return ("Cancel", "xmark", { self.cancel() })
        case .recording: return (previewOnly ? "Stop preview" : "Stop dictation", "stop.fill", stop)
        case .reading: return ("Finishing…", nil, {})
        default:
            if holdingForInsert {
                if hasAccess {
                    return ("Insert in a field…", "text.cursor", insertPending)
                }
                return ("Enable direct typing", "text.cursor", { self.showSetup(.typing) })
            }
            if cameraAccess != .authorized && pending.isEmpty {
                return ("Set up camera", "video", { self.showSetup(.camera) })
            }
            if !hasAccess { return ("Enable direct typing", "text.cursor", { self.showSetup(.typing) }) }
            return ("Start dictation", nil, {
                // A menu click can leave another app's field in focus.
                guard self.canConfigure, !self.holdingForInsert else { return }
                if fromMenuBar, self.externalApp != nil { self.toggle() }
                else { self.startFromWindow() }
            })
        }
    }

    func startFromWindow() {
        guard !phase.active else { return }
        setup = nil
        phase = .waiting
        chooseField()
    }

    func previewCamera() {
        guard !phase.active, sheet == nil, pending.isEmpty, !holdingForInsert else { return }
        start(previewOnly: true)
    }

    /// Replace held words during review. Ignored unless words are waiting to insert.
    func revisePending(_ text: String) {
        guard holdingForInsert, !phase.active else { return }
        pending = text
    }

    private var externalApp: NSRunningApplication? {
        guard let app = NSWorkspace.shared.frontmostApplication,
              app.processIdentifier != ProcessInfo.processInfo.processIdentifier else { return nil }
        return app
    }

    private func start(previewOnly: Bool = false) {
        setup = nil
        refreshAccess()
        let app = previewOnly ? nil : externalApp
        work?.cancel()
        reset()
        self.previewOnly = previewOnly
        lastPreview = -.infinity
        seconds = 0
        phase = .starting
        work = Task { [self] in
            // Starting from the menu or a shortcut must leave the field in focus.
            // If direct typing is unavailable, keep the words for Insert.
            guard !Task.isCancelled else { return }
            if hasAccess, let app {
                let field = await TextTarget.capture(in: app.processIdentifier)
                guard !Task.isCancelled else { return }
                if field != nil { destination = app.localizedName ?? "text field" }
                target = field
            }
            // A preview is practice, and secure input can mean a password. Keep neither.
            if history.enabled && !previewOnly && !IsSecureEventInputEnabled() {
                log = DictationLog(language: language, modelVersion: modelVersion)
                if target != nil { log?.destinationApp = app?.bundleIdentifier }
            }
            let allowed = await requestCamera()
            guard !Task.isCancelled else { return }
            guard allowed else {
                cancel(with: .problem("Allow camera access"))
                return
            }
            let stream = Recognizer(language: language, phrases: phrases, bonus: bonusHeader())
            recognizer = stream
            do {
                try await camera.start { [weak self] frame in self?.receive(frame) }
                try Task.checkCancellation()
                phase = .recording
                watchCamera()
                try await stream.run(onDraft: { self.draft = $0 },
                                     onReading: { self.log?.reading($0, final: $1) },
                                     onText: write)
                try Task.checkCancellation()
                saveLog()
                recognizer = nil
                target = nil
                if pending.isEmpty {
                    phase = .inserted
                } else {
                    originalHeld = pending
                    phase = .review
                }
            } catch {
                guard !Task.isCancelled else { return }
                let message = switch error {
                case is Camera.Failure: "Camera unavailable"
                case Recognizer.Failure.noMotion:
                    lastPreview.isFinite ? "No lip movement" : "Face not visible"
                case Recognizer.Failure.noWords: "No words recognized"
                case Recognizer.Failure.noMatch: "No clear phrase match"
                case Recognizer.Failure.tooLong: "Try a shorter phrase"
                default: "Couldn’t read this clip"
                }
                cancel(with: .problem(message))
            }
        }
    }

    private var modelVersion: String {
        // Never record the name of a custom model file.
        let custom = ModelFiles().model(for: language).path.contains("/custom-")
        let app = Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String
        return "\(language.rawValue)-\(custom ? "custom" : "default")@\(app ?? "dev")"
    }

    /// The personalization hint for the decoder. It stays empty unless the
    /// user allows learning from the history, so a stock decode is both the
    /// default and the fallback.
    private func bonusHeader() -> Data {
        let model = ModelFiles().model(for: language)
        return personalization.bonusHeader(language: language,
                                           vocabulary: model.appendingPathExtension("txt"))
    }

    private func saveLog() {
        defer { log = nil }
        guard let log, !transcript.isEmpty, !IsSecureEventInputEnabled() else { return }
        let entry = log.save(to: history, text: transcript, held: !pending.isEmpty)
        if !pending.isEmpty { held = entry }
    }

    private func insertFailure(hadField: Bool) -> History.InsertFailure {
        if !AXIsProcessTrusted() { return .noAccess }
        return hadField ? .rejected : .noField
    }

    private func write(_ chunk: String, final: Bool) async -> Bool {
        var inserted = false
        if let target, AXIsProcessTrusted() { inserted = await target.insert(chunk) }
        guard !Task.isCancelled else { return false }
        if !inserted {
            if !previewOnly { log?.failed(insertFailure(hadField: target != nil)) }
            // Never follow a change of focus. Refine unwritten words until the
            // pause, then keep just that suffix for an explicit retry.
            target = nil
            destination = nil
            guard final else { return false }
            pending += (pending.isEmpty ? "" : " ") + chunk
        }
        transcript += (transcript.isEmpty ? "" : " ") + chunk
        return true
    }

    func insertPending() {
        guard !phase.active, pendingInsertable else { return }
        refreshAccess()
        guard hasAccess else { showSetup(.typing); return }
        guard let app = externalApp else { chooseField(); return }
        work?.cancel()
        phase = .reading
        work = Task {
            let field = await TextTarget.capture(in: app.processIdentifier)
            guard !Task.isCancelled, pendingInsertable else { return }
            guard AXIsProcessTrusted(), await field?.insert(pending) == true else {
                guard !Task.isCancelled else { return }
                if held != nil { history.insertFailed(insertFailure(hadField: field != nil)) }
                phase = .problem("Choose an editable field")
                return
            }
            finishHeldInsert(app: app.bundleIdentifier, name: app.localizedName)
        }
    }

    /// Completes a successful insert of held words. The field receives `pending`
    /// (the edited text). History records `from` = original held words, `to` =
    /// the edited text when they differ.
    func finishHeldInsert(app: String? = nil, name: String? = nil) {
        guard holdingForInsert else { return }
        if originalHeld != pending, let range = transcript.range(of: originalHeld, options: .backwards) {
            transcript.replaceSubrange(range, with: pending)
        }
        if let held {
            history.inserted(held, held: originalHeld, reviewed: pending, app: app)
        }
        held = nil
        originalHeld = ""
        pending = ""
        destination = name
        phase = .inserted
    }

    /// Same state as a finished dictation whose words were not typed.
    func enterReview(holding text: String, transcript: String? = nil) {
        reset()
        self.transcript = transcript ?? text
        pending = text
        originalHeld = text
        phase = .review
        if history.enabled {
            let log = DictationLog(language: language, modelVersion: modelVersion)
            held = log.save(to: history, text: self.transcript, held: true)
        }
    }

    private func watchCamera() {
        lastFace = .now
        lastFrame = .now
        let start = ContinuousClock.now
        timer = Task {
            while !Task.isCancelled {
                do { try await Task.sleep(for: .milliseconds(500)) } catch { return }
                seconds = Int(start.duration(to: .now).components.seconds)
                if lastFrame.duration(to: .now) > .seconds(4) {
                    cancel(with: .problem("Camera disconnected"))
                    return
                }
                if lastFace.duration(to: .now) > .seconds(12) {
                    cancel(with: .problem("Face not visible"))
                    return
                }
                if seconds >= 120 { stop(); return }
            }
        }
    }

    private func receive(_ frame: MouthFrame?) {
        guard phase == .recording || phase == .starting else { return }
        lastFrame = .now
        guard let frame else {
            if lastFace.duration(to: .now) > .milliseconds(320), preview != nil {
                preview = nil
                recognizer?.pause()
            }
            return
        }
        lastFace = .now
        recognizer?.append(frame)
        guard frame.time - lastPreview >= 0.08,
              let source = CGDataProvider(data: frame.pixels as CFData) else { return }
        lastPreview = frame.time
        preview = CGImage(
            width: MouthFrame.side, height: MouthFrame.side, bitsPerComponent: 8, bitsPerPixel: 8,
            bytesPerRow: MouthFrame.side, space: CGColorSpaceCreateDeviceGray(),
            bitmapInfo: [], provider: source, decode: nil, shouldInterpolate: true, intent: .defaultIntent
        )
    }

    private func stop() {
        guard phase == .recording else { return }
        timer?.cancel()
        preview = nil
        phase = .reading
        log?.stop()
        recognizer?.finish()
        Task { await camera.stop() }
    }

    func cancel(with reason: Phase = .idle) {
        work?.cancel()
        timer?.cancel()
        recognizer?.finish()
        recognizer = nil
        target = nil
        preview = nil
        draft = ""
        if reason == .idle {
            reset()
        } else if !pending.isEmpty, originalHeld.isEmpty {
            originalHeld = pending
        }
        phase = reason
        Task { await camera.stop() }
    }

    private func reset() {
        transcript = ""
        draft = ""
        previewOnly = false
        pending = ""
        originalHeld = ""
        destination = nil
        target = nil
        log = nil
        held = nil
    }

    func clear() {
        work?.cancel()
        reset()
        phase = .idle
    }

    enum PrivacyPane: String {
        case camera = "Camera"
        case accessibility = "Accessibility"
    }

    func openSettings(_ pane: PrivacyPane) {
        refreshAccess()
        if pane == .accessibility && !hasAccess {
            let options = ["AXTrustedCheckOptionPrompt": true] as CFDictionary
            _ = AXIsProcessTrustedWithOptions(options)
        }
        if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_\(pane.rawValue)") {
            NSWorkspace.shared.open(url)
        }
        // Settings stays in front when the user grants access.
        accessCheck?.cancel()
        accessCheck = Task {
            for _ in 0..<90 {
                do { try await Task.sleep(for: .seconds(1)) } catch { return }
                refreshAccess()
                if pane == .accessibility ? hasAccess : cameraAccess == .authorized { return }
            }
        }
    }
}
