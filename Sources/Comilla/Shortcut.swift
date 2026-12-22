import AppKit
import Carbon.HIToolbox
import Foundation
import Observation

// MARK: - Key combination

/// A dictation hot key. Stored in UserDefaults as a plist dictionary
/// `{modifiers, keyCode}` using Carbon modifier masks (`cmdKey` 256, `shiftKey`
/// 512, `optionKey` 2048, `controlKey` 4096) and Carbon virtual key codes.
///
/// Keys: `dictationShortcut` (primary, default Control+P) and
/// `dictationShortcutSecondary` (default Command+P). Enable/disable stays on
/// `controlShortcutOff` / `shortcutOff`. The GPUI shell reads the same keys.
struct KeyStroke: Codable, Equatable, Hashable, Sendable {
    static let primaryPreference = "dictationShortcut"
    static let secondaryPreference = "dictationShortcutSecondary"

    var modifiers: UInt32
    var keyCode: UInt32

    static let controlP = KeyStroke(modifiers: UInt32(controlKey), keyCode: UInt32(kVK_ANSI_P))
    static let commandP = KeyStroke(modifiers: UInt32(cmdKey), keyCode: UInt32(kVK_ANSI_P))

    enum Validation: Equatable {
        case ok, missingModifier, conflict
    }

    var label: String {
        if modifierSymbols.isEmpty { return keyName }
        if modifierSymbols == "Ctrl" { return "Ctrl " + keyName }
        return modifierSymbols + keyName
    }

    func validated(against other: KeyStroke?) -> Validation {
        if isBarePrintable { return .missingModifier }
        if self == other { return .conflict }
        return .ok
    }

    static func load(from defaults: UserDefaults, key: String) -> KeyStroke? {
        guard let dictionary = defaults.dictionary(forKey: key) else { return nil }
        return KeyStroke(dictionary: dictionary)
    }

    func save(to defaults: UserDefaults, key: String) {
        defaults.set(["modifiers": Int(modifiers), "keyCode": Int(keyCode)], forKey: key)
    }

    init(modifiers: UInt32, keyCode: UInt32) {
        self.modifiers = modifiers
        self.keyCode = keyCode
    }

    init?(dictionary: [String: Any]) {
        func int(_ value: Any?) -> Int? {
            if let number = value as? Int { return number }
            if let number = value as? NSNumber { return number.intValue }
            return nil
        }
        guard let modifiers = int(dictionary["modifiers"]),
              let keyCode = int(dictionary["keyCode"]) else { return nil }
        self.modifiers = UInt32(modifiers)
        self.keyCode = UInt32(keyCode)
    }

    /// Interprets a local key-down. Escape returns nil so the recorder can cancel.
    static func fromKeyDown(keyCode: UInt16, flags: NSEvent.ModifierFlags) -> KeyStroke? {
        if Int(keyCode) == kVK_Escape { return nil }
        return KeyStroke(modifiers: carbonModifiers(flags), keyCode: UInt32(keyCode))
    }

    static func carbonModifiers(_ flags: NSEvent.ModifierFlags) -> UInt32 {
        var carbon: UInt32 = 0
        if flags.contains(.control) { carbon |= UInt32(controlKey) }
        if flags.contains(.option) { carbon |= UInt32(optionKey) }
        if flags.contains(.shift) { carbon |= UInt32(shiftKey) }
        if flags.contains(.command) { carbon |= UInt32(cmdKey) }
        return carbon
    }

    static func resolved(primary: KeyStroke?, secondary: KeyStroke?) -> (KeyStroke, KeyStroke) {
        var first = primary ?? .controlP
        var second = secondary ?? .commandP
        if first.validated(against: nil) != .ok { first = .controlP }
        if second.validated(against: first) != .ok { second = .commandP }
        if first.validated(against: second) != .ok { first = .controlP }
        return (first, second)
    }

    private var isBarePrintable: Bool {
        modifiers & Self.modifierMask == 0 && Self.isPrintable(keyCode)
    }

    private static let modifierMask = UInt32(cmdKey | controlKey | optionKey | shiftKey)

    var modifierSymbols: String {
        var ctrl = false
        var symbols = ""
        if modifiers & UInt32(controlKey) != 0 { ctrl = true }
        if modifiers & UInt32(optionKey) != 0 { symbols += "⌥" }
        if modifiers & UInt32(shiftKey) != 0 { symbols += "⇧" }
        if modifiers & UInt32(cmdKey) != 0 { symbols += "⌘" }
        if ctrl && symbols.isEmpty { return "Ctrl" }
        if ctrl { return "Ctrl " + symbols }
        return symbols
    }

    var keyName: String {
        switch Int(keyCode) {
        case kVK_ANSI_A: "A"
        case kVK_ANSI_B: "B"
        case kVK_ANSI_C: "C"
        case kVK_ANSI_D: "D"
        case kVK_ANSI_E: "E"
        case kVK_ANSI_F: "F"
        case kVK_ANSI_G: "G"
        case kVK_ANSI_H: "H"
        case kVK_ANSI_I: "I"
        case kVK_ANSI_J: "J"
        case kVK_ANSI_K: "K"
        case kVK_ANSI_L: "L"
        case kVK_ANSI_M: "M"
        case kVK_ANSI_N: "N"
        case kVK_ANSI_O: "O"
        case kVK_ANSI_P: "P"
        case kVK_ANSI_Q: "Q"
        case kVK_ANSI_R: "R"
        case kVK_ANSI_S: "S"
        case kVK_ANSI_T: "T"
        case kVK_ANSI_U: "U"
        case kVK_ANSI_V: "V"
        case kVK_ANSI_W: "W"
        case kVK_ANSI_X: "X"
        case kVK_ANSI_Y: "Y"
        case kVK_ANSI_Z: "Z"
        case kVK_ANSI_0: "0"
        case kVK_ANSI_1: "1"
        case kVK_ANSI_2: "2"
        case kVK_ANSI_3: "3"
        case kVK_ANSI_4: "4"
        case kVK_ANSI_5: "5"
        case kVK_ANSI_6: "6"
        case kVK_ANSI_7: "7"
        case kVK_ANSI_8: "8"
        case kVK_ANSI_9: "9"
        case kVK_ANSI_Equal: "="
        case kVK_ANSI_Minus: "-"
        case kVK_ANSI_RightBracket: "]"
        case kVK_ANSI_LeftBracket: "["
        case kVK_ANSI_Quote: "'"
        case kVK_ANSI_Semicolon: ";"
        case kVK_ANSI_Backslash: "\\"
        case kVK_ANSI_Comma: ","
        case kVK_ANSI_Slash: "/"
        case kVK_ANSI_Period: "."
        case kVK_ANSI_Grave: "`"
        case kVK_Space: "Space"
        case kVK_Return: "Return"
        case kVK_Tab: "Tab"
        case kVK_Delete: "Delete"
        case kVK_ForwardDelete: "Fwd Del"
        case kVK_Escape: "Esc"
        case kVK_F1: "F1"
        case kVK_F2: "F2"
        case kVK_F3: "F3"
        case kVK_F4: "F4"
        case kVK_F5: "F5"
        case kVK_F6: "F6"
        case kVK_F7: "F7"
        case kVK_F8: "F8"
        case kVK_F9: "F9"
        case kVK_F10: "F10"
        case kVK_F11: "F11"
        case kVK_F12: "F12"
        case kVK_F13: "F13"
        case kVK_F14: "F14"
        case kVK_F15: "F15"
        case kVK_F16: "F16"
        case kVK_F17: "F17"
        case kVK_F18: "F18"
        case kVK_F19: "F19"
        case kVK_F20: "F20"
        case kVK_Home: "Home"
        case kVK_End: "End"
        case kVK_PageUp: "Page Up"
        case kVK_PageDown: "Page Down"
        case kVK_LeftArrow: "←"
        case kVK_RightArrow: "→"
        case kVK_DownArrow: "↓"
        case kVK_UpArrow: "↑"
        case kVK_ANSI_Keypad0: "Keypad 0"
        case kVK_ANSI_Keypad1: "Keypad 1"
        case kVK_ANSI_Keypad2: "Keypad 2"
        case kVK_ANSI_Keypad3: "Keypad 3"
        case kVK_ANSI_Keypad4: "Keypad 4"
        case kVK_ANSI_Keypad5: "Keypad 5"
        case kVK_ANSI_Keypad6: "Keypad 6"
        case kVK_ANSI_Keypad7: "Keypad 7"
        case kVK_ANSI_Keypad8: "Keypad 8"
        case kVK_ANSI_Keypad9: "Keypad 9"
        case kVK_ANSI_KeypadDecimal: "Keypad ."
        case kVK_ANSI_KeypadDivide: "Keypad /"
        case kVK_ANSI_KeypadMultiply: "Keypad *"
        case kVK_ANSI_KeypadMinus: "Keypad -"
        case kVK_ANSI_KeypadPlus: "Keypad +"
        case kVK_ANSI_KeypadEnter: "Keypad Enter"
        case kVK_ANSI_KeypadEquals: "Keypad ="
        default: "Key \(keyCode)"
        }
    }

    private static func isPrintable(_ keyCode: UInt32) -> Bool {
        switch Int(keyCode) {
        case kVK_ANSI_A, kVK_ANSI_S, kVK_ANSI_D, kVK_ANSI_F, kVK_ANSI_H, kVK_ANSI_G, kVK_ANSI_Z,
             kVK_ANSI_X, kVK_ANSI_C, kVK_ANSI_V, kVK_ANSI_B, kVK_ANSI_Q, kVK_ANSI_W, kVK_ANSI_E,
             kVK_ANSI_R, kVK_ANSI_Y, kVK_ANSI_T, kVK_ANSI_1, kVK_ANSI_2, kVK_ANSI_3, kVK_ANSI_4,
             kVK_ANSI_6, kVK_ANSI_5, kVK_ANSI_Equal, kVK_ANSI_9, kVK_ANSI_7, kVK_ANSI_Minus,
             kVK_ANSI_8, kVK_ANSI_0, kVK_ANSI_RightBracket, kVK_ANSI_O, kVK_ANSI_U,
             kVK_ANSI_LeftBracket, kVK_ANSI_I, kVK_ANSI_P, kVK_ANSI_L, kVK_ANSI_J, kVK_ANSI_Quote,
             kVK_ANSI_K, kVK_ANSI_Semicolon, kVK_ANSI_Backslash, kVK_ANSI_Comma, kVK_ANSI_Slash,
             kVK_ANSI_N, kVK_ANSI_M, kVK_ANSI_Period, kVK_ANSI_Grave, kVK_ISO_Section,
             kVK_ANSI_KeypadDecimal, kVK_ANSI_KeypadMultiply, kVK_ANSI_KeypadPlus,
             kVK_ANSI_KeypadDivide, kVK_ANSI_KeypadEnter, kVK_ANSI_KeypadMinus,
             kVK_ANSI_KeypadEquals, kVK_ANSI_Keypad0, kVK_ANSI_Keypad1, kVK_ANSI_Keypad2,
             kVK_ANSI_Keypad3, kVK_ANSI_Keypad4, kVK_ANSI_Keypad5, kVK_ANSI_Keypad6,
             kVK_ANSI_Keypad7, kVK_ANSI_Keypad8, kVK_ANSI_Keypad9,
             kVK_Space, kVK_Return, kVK_Tab, kVK_Delete:
            true
        default:
            false
        }
    }
}

enum ShortcutError: Error, Equatable {
    case installHandlerFailed(OSStatus)
    case registerFailed(OSStatus)
}

/// Each shortcut owns its registration so a conflict does not disable the other key.
@MainActor
@Observable
final class Shortcut {
    enum Slot: String, CaseIterable, Hashable {
        case primary, secondary

        var preferenceKey: String {
            self == .primary ? KeyStroke.primaryPreference : KeyStroke.secondaryPreference
        }
        var offKey: String { self == .primary ? "controlShortcutOff" : "shortcutOff" }
        var defaultStroke: KeyStroke { self == .primary ? .controlP : .commandP }
        var title: String { self == .primary ? "Start/stop dictation" : "Secondary" }
    }

    let slot: Slot
    var stroke: KeyStroke
    private var registration: HotKeyRegistration?
    private(set) var conflict = false

    init(_ slot: Slot = .primary, stroke: KeyStroke? = nil) {
        self.slot = slot
        self.stroke = stroke ?? slot.defaultStroke
    }

    var isRegistered: Bool { registration != nil }

    var hotKeyID: EventHotKeyID? { registration?.hotKeyID }

    var label: String { stroke.label }

    /// A second call replaces the earlier action.
    func register(_ action: @escaping @MainActor () -> Void) throws {
        unregister()
        defer { conflict = registration == nil }
        registration = try HotKeyRegistration(
            keyCode: stroke.keyCode,
            modifiers: stroke.modifiers,
            action: action
        )
    }

    func unregister() {
        registration = nil
        conflict = false
    }
}

/// Owns one Carbon hot key and its event handler. Deinit releases both.
final class HotKeyRegistration {
    nonisolated static let signature: OSType = 0x534C_5052 // "SLPR"
    private static var nextID: UInt32 = 1

    let hotKeyID: EventHotKeyID
    private let action: @MainActor () -> Void
    private var isPressed = false
    private nonisolated(unsafe) var handlerRef: EventHandlerRef?
    private nonisolated(unsafe) var hotKeyRef: EventHotKeyRef?

    init(keyCode: UInt32, modifiers: UInt32, action: @escaping @MainActor () -> Void) throws {
        hotKeyID = EventHotKeyID(signature: Self.signature, id: Self.nextID)
        Self.nextID &+= 1
        self.action = action

        var eventTypes = [
            EventTypeSpec(eventClass: OSType(kEventClassKeyboard), eventKind: UInt32(kEventHotKeyPressed)),
            EventTypeSpec(eventClass: OSType(kEventClassKeyboard), eventKind: UInt32(kEventHotKeyReleased)),
        ]
        let installStatus = InstallEventHandler(
            GetApplicationEventTarget(),
            hotKeyEventHandler,
            eventTypes.count,
            &eventTypes,
            Unmanaged.passUnretained(self).toOpaque(),
            &handlerRef
        )
        guard installStatus == noErr else {
            throw ShortcutError.installHandlerFailed(installStatus)
        }

        let registerStatus = RegisterEventHotKey(
            keyCode,
            modifiers,
            hotKeyID,
            GetApplicationEventTarget(),
            OptionBits(0),
            &hotKeyRef
        )
        guard registerStatus == noErr else {
            // Deinit does not run when init throws, so clean up here.
            if let handlerRef { RemoveEventHandler(handlerRef) }
            handlerRef = nil
            throw ShortcutError.registerFailed(registerStatus)
        }
    }

    deinit {
        if let hotKeyRef { UnregisterEventHotKey(hotKeyRef) }
        if let handlerRef { RemoveEventHandler(handlerRef) }
    }

    /// Returns `noErr` when the event belongs to this hot key.
    func handle(id: EventHotKeyID, kind: UInt32) -> OSStatus {
        guard id.signature == hotKeyID.signature, id.id == hotKeyID.id else {
            return OSStatus(eventNotHandledErr)
        }
        switch Int(kind) {
        case kEventHotKeyPressed:
            guard !isPressed else { return noErr }
            isPressed = true
            action()
        case kEventHotKeyReleased:
            isPressed = false
        default:
            return OSStatus(eventNotHandledErr)
        }
        return noErr
    }
}

/// Carbon sends hot key events on the main thread through the application event target.
private nonisolated let hotKeyEventHandler: EventHandlerUPP = { _, event, userData in
    guard let event, let userData else { return OSStatus(eventNotHandledErr) }
    var id = EventHotKeyID()
    let status = GetEventParameter(
        event,
        EventParamName(kEventParamDirectObject),
        EventParamType(typeEventHotKeyID),
        nil,
        MemoryLayout<EventHotKeyID>.size,
        nil,
        &id
    )
    guard status == noErr else { return OSStatus(eventNotHandledErr) }
    let kind = GetEventKind(event)
    let address = UInt(bitPattern: userData)
    return MainActor.assumeIsolated {
        guard let pointer = UnsafeRawPointer(bitPattern: address) else { return OSStatus(eventNotHandledErr) }
        let registration = Unmanaged<HotKeyRegistration>.fromOpaque(pointer).takeUnretainedValue()
        return registration.handle(id: id, kind: kind)
    }
}

/// Captures the next local key-down for the Settings recorder.
@MainActor
final class ShortcutRecorder {
    private var monitor: Any?

    func start(accept: @escaping (KeyStroke) -> Bool, cancel: @escaping () -> Void) {
        stop()
        monitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] event in
            if let stroke = KeyStroke.fromKeyDown(keyCode: event.keyCode, flags: event.modifierFlags) {
                if accept(stroke) { self?.stop() }
            } else {
                cancel()
                self?.stop()
            }
            return nil
        }
    }

    func stop() {
        if let monitor { NSEvent.removeMonitor(monitor) }
        monitor = nil
    }
}
