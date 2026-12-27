import AppKit
import ApplicationServices
import Carbon.HIToolbox
import Foundation

// MARK: - Text insertion

/// The minimum Accessibility surface that `TextTarget` needs. Tests use a fake.
@MainActor
protocol TextElement: AnyObject {
    var processID: pid_t? { get }
    var isTerminalInput: Bool { get }
    func string(_ attribute: String) -> String?
    func range(_ attribute: String) -> CFRange?
    func isSettable(_ attribute: String) -> Bool
    func set(_ attribute: String, string: String) -> Bool
    func set(_ attribute: String, range: CFRange) -> Bool
    func isSameElement(as other: any TextElement) -> Bool
}

private extension TextElement {
    var selectionRange: NSRange? {
        range(kAXSelectedTextRangeAttribute).map { NSRange(location: $0.location, length: $0.length) }
    }
}

/// The text field that had keyboard focus when dictation started.
///
/// `insert(_:)` writes only into that same field and can run once for each
/// chunk of a dictation. In a document, check the caret after every write.
/// A terminal owns its cursor and receives text through a hidden input.
/// Always check focus and secure input. Never write to the clipboard.
/// The caller must check Accessibility permission and handle a `false` result.
@MainActor
final class TextTarget {
    private let element: any TextElement
    private let terminal: Bool
    private let currentFocus: () -> (any TextElement)?
    private let secureInputEnabled: () -> Bool
    private let settleDelays: [Duration]
    /// The selection that the next insertion must find.
    private var expectedSelection: NSRange?
    // Some editors expose a caret but omit the field value.
    private var lastTypedCharacter: Character?
    /// Pause further writes until the editor confirms the previous one.
    private var isStopped = false

    init(
        element: any TextElement,
        currentFocus: @escaping () -> (any TextElement)?,
        secureInputEnabled: @escaping () -> Bool,
        settleDelays: [Duration] = [.milliseconds(10), .milliseconds(20), .milliseconds(50), .milliseconds(120)]
    ) {
        self.element = element
        terminal = element.isTerminalInput
        self.currentFocus = currentFocus
        self.secureInputEnabled = secureInputEnabled
        self.settleDelays = settleDelays
        expectedSelection = terminal ? nil : element.selectionRange
    }

    /// Captures the focused editable text element. Returns nil when there is no
    /// such element, when it is secure, or when Accessibility access is missing.
    static func capture(in pid: pid_t) async -> TextTarget? {
        await capture {
            guard NSWorkspace.shared.frontmostApplication?.processIdentifier == pid else { return nil }
            return AXTextElement.focused()
        }
    }

    static func capture(
        secureInputEnabled: @escaping () -> Bool = { IsSecureEventInputEnabled() },
        using focus: @escaping () -> (any TextElement)?
    ) async -> TextTarget? {
        var element = focus()
        if element == nil {
            // WebKit can build its Accessibility tree after the first request.
            do { try await Task.sleep(for: .milliseconds(50)) } catch { return nil }
            element = focus()
        }
        guard let element else { return nil }
        let target = TextTarget(element: element, currentFocus: focus, secureInputEnabled: secureInputEnabled)
        guard target.isUsable(element) else { return nil }
        return target
    }

    /// Inserts `text` at the selection of the captured field. It replaces the
    /// selected text, if any. At a caret it adds the spaces that separate words.
    /// Returns true only when the insertion happened.
    func insert(_ transcript: String) async -> Bool {
        guard !isStopped, !transcript.isEmpty,
              transcript.rangeOfCharacter(from: .controlCharacters) == nil, stillFocused()
        else { return false }
        // xterm forwards the input, then resets its hidden text area.
        // Its value and selection do not represent the terminal prompt.
        let before = terminal ? nil : element.string(kAXValueAttribute)
        let text = Self.spaced(transcript, in: before, at: expectedSelection, after: lastTypedCharacter)
        // Do not fall back after a reported success: a late update could insert the text twice.
        if element.isSettable(kAXSelectedTextAttribute), element.set(kAXSelectedTextAttribute, string: text) {
            if terminal {
                lastTypedCharacter = text.last
                return true
            }
            return await confirm(text, replacing: expectedSelection, in: before)
        }
        guard let before, stillFocused(), element.string(kAXValueAttribute) == before else { return false }
        return replaceValue(in: before, with: text)
    }

    private func stillFocused() -> Bool {
        guard !Task.isCancelled, let focused = currentFocus(), focused.isSameElement(as: element),
              isUsable(element) else { return false }
        return terminal || element.selectionRange == expectedSelection
    }

    func isUsable(_ candidate: any TextElement) -> Bool {
        guard !secureInputEnabled(), !Self.isSecure(candidate) else { return false }
        return candidate.isSettable(kAXSelectedTextAttribute) || (!terminal && canReplaceValue(of: candidate))
    }

    private func canReplaceValue(of field: any TextElement) -> Bool {
        // Replacing a whole rich text document can erase its formatting.
        field.string(kAXRoleAttribute) == kAXTextFieldRole && field.isSettable(kAXValueAttribute)
    }

    static func isSecure(_ element: any TextElement) -> Bool {
        let secure = kAXSecureTextFieldSubrole as String
        return element.string(kAXRoleAttribute) == secure || element.string(kAXSubroleAttribute) == secure
    }

    /// Fallback for fields that do not accept AXSelectedText.
    private func replaceValue(in value: String, with text: String) -> Bool {
        guard canReplaceValue(of: element), let selection = expectedSelection else { return false }
        let range = CFRange(location: selection.location, length: selection.length)
        guard let edit = Self.replacing(range, in: value, with: text),
              element.set(kAXValueAttribute, string: edit.value)
        else { return false }
        _ = element.set(kAXSelectedTextRangeAttribute, range: CFRange(location: edit.caret, length: 0))
        let caret = NSRange(location: edit.caret, length: 0)
        guard element.string(kAXValueAttribute) == edit.value else {
            isStopped = true
            return false
        }
        if element.selectionRange == caret {
            expectedSelection = caret
            lastTypedCharacter = text.last
        } else {
            isStopped = true
        }
        return true
    }

    /// Waits until the field shows `text` directly before a caret. Some apps,
    /// such as web editors, apply a write a moment later. Others report success
    /// and ignore the write.
    private func confirm(_ text: String, replacing selection: NSRange?, in before: String?) async -> Bool {
        isStopped = true
        let length = before.map { $0.utf16.count - (selection?.length ?? 0) + text.utf16.count }
        for delay in [.zero] + settleDelays {
            if delay > .zero {
                do { try await Task.sleep(for: delay) } catch { return false }
            }
            let value = element.string(kAXValueAttribute)
            guard let caret = element.selectionRange, caret.length == 0 else { continue }
            let confirmed: Bool
            if let value {
                confirmed = value.utf16.count == length && Self.text(value, endsAt: caret.location, with: text)
            } else {
                // The app hides its value. The caret is the only evidence.
                confirmed = before == nil && caret.location == selection.map { $0.location + text.utf16.count }
            }
            if confirmed {
                expectedSelection = caret
                lastTypedCharacter = text.last
                isStopped = false
                return true
            }
        }
        // The write is not where this target expects it. Stop further writes.
        guard let before else { return true }
        return element.string(kAXValueAttribute).map { $0 != before } ?? false
    }

    /// Adds a space before `chunk` after a word or punctuation, and a space after
    /// it before a word. It changes nothing when it replaces selected text.
    static func spaced(_ chunk: String, in value: String?, at selection: NSRange?,
                       after lastTyped: Character? = nil) -> String {
        guard let first = chunk.first, let last = chunk.last, !first.isWhitespace else { return chunk }
        if let selection, selection.length != 0 || selection.location < 0 { return chunk }
        var previous = lastTyped
        var next: Character?
        if let value {
            let utf16 = value.utf16
            guard let selection,
                  let index = utf16.index(utf16.startIndex, offsetBy: selection.location, limitedBy: utf16.endIndex),
                  let caret = index.samePosition(in: value) else { return chunk }
            previous = value[..<caret].last
            next = value[caret...].first
        }
        var text = chunk
        if let previous, previous.isLetter || previous.isNumber || ".!?,:;)]}”’»".contains(previous),
           !".!?,:;)]}”’»…".contains(first) {
            text = " " + text
        }
        if let next, next.isLetter || next.isNumber, !last.isWhitespace {
            text += " "
        }
        return text
    }

    /// True when `text` ends at the UTF-16 offset `end` of `value`. Web editors
    /// can show a typed space as a no-break space.
    static func text(_ value: String, endsAt end: Int, with text: String) -> Bool {
        let normalize = { (units: [UInt16]) in units.map { $0 == 0x00A0 ? 0x0020 : $0 } }
        let utf16 = Array(value.utf16)
        let inserted = Array(text.utf16)
        guard end >= inserted.count, end <= utf16.count else { return false }
        return normalize(Array(utf16[(end - inserted.count)..<end])) == normalize(inserted)
    }

    /// Replaces a UTF-16 range, as Accessibility reports it. Returns the new value
    /// and the caret location after the inserted text.
    static func replacing(_ range: CFRange, in value: String, with text: String) -> (value: String, caret: Int)? {
        let utf16 = value.utf16
        guard range.location >= 0, range.length >= 0, range.location <= utf16.count - range.length else {
            return nil
        }
        let start = utf16.index(utf16.startIndex, offsetBy: range.location)
        let end = utf16.index(start, offsetBy: range.length)
        // Refuse ranges that split a character, such as half of an emoji.
        guard let lower = start.samePosition(in: value), let upper = end.samePosition(in: value) else {
            return nil
        }
        var result = value
        result.replaceSubrange(lower..<upper, with: text)
        return (result, range.location + text.utf16.count)
    }
}

/// `TextElement` backed by a real `AXUIElement`.
final class AXTextElement: TextElement {
    let element: AXUIElement

    init(_ element: AXUIElement) {
        self.element = element
        AXUIElementSetMessagingTimeout(element, 1.0)
    }

    /// The focused element of the frontmost app.
    static func focused() -> AXTextElement? {
        let systemWide = AXUIElementCreateSystemWide()
        AXUIElementSetMessagingTimeout(systemWide, 1.0)
        // The system-wide query can fail with kAXErrorCannotComplete. Then ask
        // the frontmost app directly.
        if let app = copyElement(systemWide, kAXFocusedApplicationAttribute) {
            return focused(in: app)
        }
        guard let pid = NSWorkspace.shared.frontmostApplication?.processIdentifier else { return nil }
        return focused(in: AXUIElementCreateApplication(pid))
    }

    /// The focused element inside one app.
    static func focused(in app: AXUIElement) -> AXTextElement? {
        let application = AXTextElement(app)
        if let focused = copyElement(app, kAXFocusedUIElementAttribute) {
            return AXTextElement(focused)
        }
        // A newly opened Chromium editor may report no focus until a client
        // reads the application role. Electron also supports an explicit request.
        _ = application.string(kAXRoleAttribute)
        _ = AXUIElementSetAttributeValue(app, "AXManualAccessibility" as CFString, kCFBooleanTrue)
        guard let focused = copyElement(app, kAXFocusedUIElementAttribute) else { return nil }
        return AXTextElement(focused)
    }

    var processID: pid_t? {
        var pid: pid_t = 0
        return AXUIElementGetPid(element, &pid) == .success ? pid : nil
    }

    var isTerminalInput: Bool {
        let classes = copyValue("AXDOMClassList") as? [String]
        return classes?.contains("xterm-helper-textarea") == true
    }

    func string(_ attribute: String) -> String? {
        copyValue(attribute) as? String
    }

    func range(_ attribute: String) -> CFRange? {
        guard let value = copyValue(attribute),
              CFGetTypeID(value) == AXValueGetTypeID()
        else { return nil }
        let axValue = value as! AXValue
        var range = CFRange()
        guard AXValueGetType(axValue) == .cfRange, AXValueGetValue(axValue, .cfRange, &range) else { return nil }
        return range
    }

    func isSettable(_ attribute: String) -> Bool {
        var settable = DarwinBoolean(false)
        return AXUIElementIsAttributeSettable(element, attribute as CFString, &settable) == .success
            && settable.boolValue
    }

    func set(_ attribute: String, string: String) -> Bool {
        if attribute == kAXSelectedTextAttribute, isWebEditor {
            return insertWebText(string)
        }
        return AXUIElementSetAttributeValue(element, attribute as CFString, string as CFString) == .success
    }

    private var isWebEditor: Bool {
        var attributes: CFArray?
        guard AXUIElementCopyAttributeNames(element, &attributes) == .success,
              let names = attributes as? [String] else { return false }
        // WebKit and Chromium, which includes Electron, expose DOM attributes.
        return names.contains("AXDOMIdentifier") || names.contains("AXDOMClassList")
    }

    // WebKit can acknowledge AXSelectedText and leave the field unchanged.
    // Deliver Unicode directly to the original app without modifiers.
    private func insertWebText(_ text: String) -> Bool {
        guard let pid = processID, NSWorkspace.shared.frontmostApplication?.processIdentifier == pid,
              CGPreflightPostEventAccess(), selectionRange != nil,
              let events = Self.webEvents(for: text, terminal: isTerminalInput)
        else { return false }
        for event in events { event.postToPid(pid) }
        return true
    }

    // Prepare the full group before posting any keys. A failure must not
    // leave a partial write in the field.
    static func webEvents(for text: String, terminal: Bool) -> [CGEvent]? {
        // Some apps read only the first 20 UTF-16 units of one event. Split
        // between characters so no event holds half of a character.
        // xterm treats a multi-character event as a composition update.
        let limit = terminal ? 1 : 20
        // With the unmapped key, xterm can leave only the spaces in its
        // text area. macOS can then convert two of those spaces to a period.
        let key: CGKeyCode = terminal ? 0 : 0xffff
        var pieces: [[UniChar]] = [[]]
        for character in text {
            let units = Array(String(character).utf16)
            if !pieces[pieces.count - 1].isEmpty, pieces[pieces.count - 1].count + units.count > limit {
                pieces.append([])
            }
            pieces[pieces.count - 1] += units
        }
        var events: [CGEvent] = []
        for characters in pieces {
            for keyDown in [true, false] {
                guard let event = CGEvent(keyboardEventSource: nil, virtualKey: key, keyDown: keyDown)
                else { return nil }
                event.flags = []
                event.keyboardSetUnicodeString(stringLength: characters.count, unicodeString: characters)
                events.append(event)
            }
        }
        return events
    }

    func set(_ attribute: String, range: CFRange) -> Bool {
        var range = range
        guard let value = AXValueCreate(.cfRange, &range) else { return false }
        return AXUIElementSetAttributeValue(element, attribute as CFString, value) == .success
    }

    func isSameElement(as other: any TextElement) -> Bool {
        guard let other = other as? AXTextElement else { return false }
        return processID == other.processID && CFEqual(element, other.element)
    }

    private func copyValue(_ attribute: String) -> CFTypeRef? {
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, attribute as CFString, &value) == .success else { return nil }
        return value
    }

    private static func copyElement(_ parent: AXUIElement, _ attribute: String) -> AXUIElement? {
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(parent, attribute as CFString, &value) == .success,
              let value,
              CFGetTypeID(value) == AXUIElementGetTypeID()
        else { return nil }
        return (value as! AXUIElement)
    }
}
