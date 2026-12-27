import AppKit
import SwiftUI

@main
final class AppDelegate: NSObject, NSApplicationDelegate, NSWindowDelegate {
    private var state = Dictation()
    private let item = NSStatusBar.system.statusItem(withLength: NSStatusItem.squareLength)
    private let window = NSWindow(
        contentRect: .zero, styleMask: [.titled, .closable, .fullSizeContentView],
        backing: .buffered, defer: false
    )
    private let hud = NSPanel(
        contentRect: .zero, styleMask: [.borderless, .nonactivatingPanel],
        backing: .buffered, defer: false
    )
    private var dismissal: Task<Void, Never>?

    static func main() {
        let app = NSApplication.shared
        let delegate = AppDelegate()
        app.delegate = delegate
        app.setActivationPolicy(.accessory)
        withExtendedLifetime(delegate) { app.run() }
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        configureMenus()
        window.delegate = self
        window.isReleasedWhenClosed = false
        window.titleVisibility = .hidden
        window.titlebarAppearsTransparent = true
        window.title = "Comilla"
        window.isMovableByWindowBackground = true
        let files = ModelFiles()
        if files.downloadsEnglish && state.languages.isEmpty {
            present(ModelSetup(files: files) { [weak self] in
                self?.state = Dictation(languages: files.languages)
                self?.start()
            })
        } else {
            start()
        }
    }

    private func start() {
        guard !state.languages.isEmpty else {
            let alert = NSAlert()
            alert.messageText = "Comilla needs a language model"
            alert.informativeText = "Run Scripts/install.sh in the Comilla source folder, then open the installed app."
            alert.runModal()
            NSApp.terminate(nil)
            return
        }
        Task { await Recognizer.prepare(language: state.language) }
        let defaults = UserDefaults.standard
        // Honor an earlier choice to disable global shortcuts on upgrade.
        let wasDisabled = defaults.bool(forKey: "shortcutOff")
        for shortcut in state.shortcuts {
            let disabled = defaults.object(forKey: shortcut.slot.offKey) as? Bool ?? wasDisabled
            state.setShortcut(shortcut, enabled: !disabled)
        }
        state.prepareSetup()
        state.changed = { [weak self] in self?.updateStatus() }
        state.chooseField = { [weak self] in
            self?.window.orderOut(nil)
            NSApp.deactivate()
            self?.updateStatus()
        }
        hud.backgroundColor = .clear
        hud.isOpaque = false
        hud.hasShadow = false
        hud.hidesOnDeactivate = false
        hud.level = .floating
        hud.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .transient, .ignoresCycle]
        hud.contentView = NSHostingView(rootView: Indicator(state: state))
        hud.setContentSize(Indicator.size)
        present(Dashboard(state: state))
        let notifications = [NSWorkspace.willSleepNotification, NSWorkspace.screensDidSleepNotification,
                             NSWorkspace.sessionDidResignActiveNotification]
        for name in notifications {
            NSWorkspace.shared.notificationCenter.addObserver(self, selector: #selector(sleep),
                                                             name: name, object: nil)
        }
    }

    func applicationDidBecomeActive(_ notification: Notification) {
        state.refreshAccess()
        if window.isVisible { hud.orderOut(nil) }
    }

    func applicationDidResignActive(_ notification: Notification) {
        if state.phase.active || state.phase == .waiting || state.holdingForInsert { updateStatus() }
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        showWindow()
        return true
    }

    func windowWillClose(_ notification: Notification) {
        if state.phase.active { state.cancel() }
    }

    @objc private func sleep() {
        if state.phase.active { state.cancel() }
    }

    private func present(_ content: some View) {
        state.openWindow = { [weak self] in self?.showWindow() }
        item.menu = NSHostingMenu(rootView: ComillaOptions(state: state, inMenuBar: true))
        let panel = NSHostingController(rootView: content)
        panel.safeAreaRegions = []
        panel.sizingOptions = [.preferredContentSize, .intrinsicContentSize]
        window.contentViewController = panel
        window.setContentSize(panel.view.fittingSize)
        window.center()
        updateStatus()
        showWindow()
    }

    private func showWindow() {
        state.refreshAccess()
        hud.orderOut(nil)
        NSApp.activate(ignoringOtherApps: true)
        window.makeKeyAndOrderFront(nil)
    }

    private func updateStatus() {
        dismissal?.cancel()
        item.button?.image = state.phase == .recording
            ? NSImage(systemSymbolName: "stop.circle.fill", accessibilityDescription: "Comilla is recording")
            : ComillaMark.menuIcon
        let status = state.languages.isEmpty ? "Set up English" : state.status
        item.button?.toolTip = "Comilla · \(status)"
        item.button?.setAccessibilityHelp(status)
        guard state.setup == nil, state.phase != .idle, !(NSApp.isActive && window.isVisible) else {
            hud.orderOut(nil)
            return
        }
        let screens = NSScreen.screens
        if let screen = screens.first(where: { $0.frame.contains(NSEvent.mouseLocation) }) ?? NSScreen.main {
            let frame = screen.visibleFrame
            hud.setFrameOrigin(NSPoint(x: frame.midX - hud.frame.width / 2, y: frame.minY + 28))
        }
        hud.orderFrontRegardless()
        if !state.phase.active && state.phase != .waiting {
            dismissal = Task {
                do { try await Task.sleep(for: state.phase == .inserted ? .seconds(2) : .seconds(15)) }
                catch { return }
                hud.orderOut(nil)
            }
        }
    }

    @objc private func settings() {
        state.show(.settings)
    }

    private func configureMenus() {
        item.autosaveName = "Comilla"
        item.button?.setAccessibilityLabel("Comilla")
        // The accessory app needs the standard Edit menu to handle keyboard shortcuts.
        let menu = NSMenu()
        let appMenu = NSMenu()
        appMenu.addItem(withTitle: "About Comilla", action: #selector(NSApp.orderFrontStandardAboutPanel(_:)), keyEquivalent: "")
        appMenu.addItem(.separator())
        appMenu.addItem(withTitle: "Settings…", action: #selector(settings), keyEquivalent: ",").target = self
        appMenu.addItem(.separator())
        appMenu.addItem(withTitle: "Quit Comilla", action: #selector(NSApp.terminate(_:)), keyEquivalent: "q")
        menu.addItem(withTitle: "", action: nil, keyEquivalent: "").submenu = appMenu
        let edit = NSMenu(title: "Edit")
        for (name, action, key) in [
            ("Undo", "undo:", "z"), ("Redo", "redo:", "Z"), ("Cut", "cut:", "x"),
            ("Copy", "copy:", "c"), ("Paste", "paste:", "v"), ("Select All", "selectAll:", "a"),
        ] {
            edit.addItem(withTitle: name, action: Selector(action), keyEquivalent: key)
        }
        menu.addItem(withTitle: "", action: nil, keyEquivalent: "").submenu = edit
        NSApp.mainMenu = menu
    }
}
