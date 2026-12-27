import ApplicationServices
import Foundation
import Testing
@testable import Comilla

// MARK: - TextTarget with a fake element

@MainActor
private final class FakeElement: TextElement {
    var attributes: [String: String] = [:]
    var selection: CFRange?
    var settable: Set<String> = []
    /// When false, a write to AXSelectedText reports success but changes nothing.
    var appliesSelectedText = true
    var rejectsSelectedText = false
    /// Like a web editor: apply a selected text write only after this many value reads.
    var selectedTextDelay = 0
    /// When false, a write changes the value but leaves the caret where it was.
    var movesCaret = true
    var concealsValue = false
    private var pending: String?
    var writes: [String] = []
    var isTerminalInput = false
    var terminalText = ""
    let processID: pid_t? = 42

    init(value: String = "", selection: CFRange? = nil) {
        attributes[kAXRoleAttribute] = kAXTextFieldRole
        attributes[kAXValueAttribute] = value
        self.selection = selection ?? CFRange(location: value.utf16.count, length: 0)
        settable = [kAXSelectedTextAttribute, kAXValueAttribute, kAXSelectedTextRangeAttribute]
    }

    func string(_ attribute: String) -> String? {
        if attribute == kAXValueAttribute && concealsValue { return nil }
        if attribute == kAXSelectedTextAttribute, let value = attributes[kAXValueAttribute], let selection {
            let utf16 = Array(value.utf16)
            return String(decoding: utf16[selection.location..<(selection.location + selection.length)], as: UTF16.self)
        }
        if attribute == kAXValueAttribute, let text = pending {
            if selectedTextDelay > 0 {
                selectedTextDelay -= 1
            } else {
                pending = nil
                apply(text)
            }
        }
        return attributes[attribute]
    }

    func apply(_ text: String) {
        let edit = TextTarget.replacing(selection!, in: attributes[kAXValueAttribute] ?? "", with: text)!
        attributes[kAXValueAttribute] = edit.value
        if movesCaret { selection = CFRange(location: edit.caret, length: 0) }
    }

    func range(_ attribute: String) -> CFRange? {
        attribute == kAXSelectedTextRangeAttribute ? selection : nil
    }

    func isSettable(_ attribute: String) -> Bool { settable.contains(attribute) }

    func set(_ attribute: String, string: String) -> Bool {
        guard settable.contains(attribute) else { return false }
        writes.append(attribute)
        if attribute == kAXSelectedTextAttribute {
            if rejectsSelectedText { return false }
            if isTerminalInput {
                terminalText += string
                selection = CFRange(location: 0, length: 0)
                return true
            }
            guard appliesSelectedText else { return true }
            if selectedTextDelay > 0 { pending = string } else { apply(string) }
            return true
        }
        attributes[attribute] = string
        return true
    }

    func set(_ attribute: String, range: CFRange) -> Bool {
        guard attribute == kAXSelectedTextRangeAttribute else { return false }
        selection = range
        return true
    }

    func isSameElement(as other: any TextElement) -> Bool { other === self }
}

@MainActor
private func makeTarget(
    _ element: FakeElement,
    focus: (() -> (any TextElement)?)? = nil,
    secureInput: @escaping () -> Bool = { false }
) -> TextTarget {
    TextTarget(
        element: element,
        currentFocus: focus ?? { element },
        secureInputEnabled: secureInput,
        settleDelays: [.milliseconds(1)]
    )
}

@MainActor
struct TextTargetTests {
    @Test(arguments: [false, true])
    func webEventsKeepWordsAndAccentsInOrder(terminal: Bool) throws {
        let text = "¿Qué tal? ¡Estoy aquí! Mañana."
        let events = try #require(AXTextElement.webEvents(for: text, terminal: terminal))
        let pieces = terminal ? text.map(String.init) : [String(text.prefix(20)), String(text.dropFirst(20))]
        try #require(events.count == pieces.count * 2)
        for (index, event) in events.enumerated() {
            #expect(event.type == (index.isMultiple(of: 2) ? .keyDown : .keyUp))
            #expect(event.flags.isEmpty)
            #expect(event.getIntegerValueField(.keyboardEventKeycode) == (terminal ? 0 : 0xffff))
            var units = [UniChar](repeating: 0, count: 20)
            var count = 0
            event.keyboardGetUnicodeString(maxStringLength: units.count, actualStringLength: &count,
                                           unicodeString: &units)
            #expect(String(decoding: units.prefix(count), as: UTF16.self) == pieces[index / 2])
        }
    }

    @Test func terminalKeepsReceivingWordsWhenItsHiddenCaretResets() async {
        let field = FakeElement(value: "unrelated input")
        field.isTerminalInput = true
        let target = makeTarget(field)
        #expect(await target.insert("So this is"))
        #expect(await target.insert("part"))
        #expect(await target.insert("of the"))
        #expect(await target.insert("test"))
        #expect(field.terminalText == "So this is part of the test")
        #expect(field.attributes[kAXValueAttribute] == "unrelated input")
    }

    @Test func terminalChecksFocusAndSecurityBeforeEveryWrite() async {
        let field = FakeElement()
        field.isTerminalInput = true
        var focus = field
        var secured = false
        let target = makeTarget(field, focus: { focus }, secureInput: { secured })
        #expect(await target.insert("Hola"))
        secured = true
        #expect(!(await target.insert("secreto")))
        secured = false
        #expect(!(await target.insert("send\n")))
        field.attributes[kAXSubroleAttribute] = kAXSecureTextFieldSubrole
        #expect(!(await target.insert("secret")))
        field.attributes[kAXSubroleAttribute] = nil
        focus = FakeElement()
        #expect(!(await target.insert("other field")))
        #expect(field.terminalText == "Hola")
        #expect(focus.writes.isEmpty)
    }

    @Test func aTerminalNeverReplacesTheEntireValue() async {
        let field = FakeElement(value: "buffer")
        field.isTerminalInput = true
        field.rejectsSelectedText = true
        #expect(!(await makeTarget(field).insert("secret")))
        field.settable.remove(kAXSelectedTextAttribute)
        #expect(!(await makeTarget(field).insert("secret")))
        #expect(field.attributes[kAXValueAttribute] == "buffer")
        #expect(field.writes == [kAXSelectedTextAttribute])
    }

    @Test(arguments: [false, true])
    func capturesWebFieldThatAppearsAfterFirstRequest(secure: Bool) async {
        let field = FakeElement()
        var requests = 0
        let target = await TextTarget.capture(secureInputEnabled: { secure }) {
            requests += 1
            return requests == 1 ? nil : field
        }
        #expect(requests == 2)
        if secure {
            #expect(target == nil)
            #expect(field.writes.isEmpty)
        } else {
            #expect(await target?.insert("Ready") == true)
            #expect(field.attributes[kAXValueAttribute] == "Ready")
        }
    }

    @Test func prefersSelectedTextAndReplacesSelection() async {
        let field = FakeElement(value: "Hello there", selection: CFRange(location: 6, length: 5))
        #expect(await makeTarget(field).insert("world"))
        #expect(field.attributes[kAXValueAttribute] == "Hello world")
        #expect(field.writes == [kAXSelectedTextAttribute])
    }

    @Test func consecutivePhrasesHaveOneSpace() async {
        for selectedText in [true, false] {
            let field = FakeElement()
            if !selectedText { field.settable.remove(kAXSelectedTextAttribute) }
            #expect(await makeTarget(field).insert("Come in."))
            #expect(await makeTarget(field).insert("¿Qué tal?"))
            #expect(field.attributes[kAXValueAttribute] == "Come in. ¿Qué tal?")
            let spaced = FakeElement(value: "Hola ")
            if !selectedText { spaced.settable.remove(kAXSelectedTextAttribute) }
            #expect(await makeTarget(spaced).insert("mundo"))
            #expect(spaced.attributes[kAXValueAttribute] == "Hola mundo")
        }
    }

    /// Runs `body` with a field that uses AXSelectedText and with one that needs the value fallback.
    private func forBothMethods(_ value: String, caret: Int? = nil, _ body: (FakeElement) async -> Void) async {
        for selectedText in [true, false] {
            let field = FakeElement(value: value, selection: caret.map { CFRange(location: $0, length: 0) })
            if !selectedText { field.settable.remove(kAXSelectedTextAttribute) }
            await body(field)
        }
    }

    @Test func oneTargetInsertsConsecutiveChunks() async {
        await forBothMethods("") { field in
            let target = makeTarget(field)
            for chunk in ["Hola", "mundo", ",", "¿qué tal?", "Fine"] {
                #expect(await target.insert(chunk))
            }
            #expect(field.attributes[kAXValueAttribute] == "Hola mundo, ¿qué tal? Fine")
        }
    }

    @Test func chunksInTheMiddleOfAFieldKeepWordsApart() async {
        // Caret after a word, then caret before a word.
        for caret in [5, 6] {
            await forBothMethods("Hello world", caret: caret) { field in
                let target = makeTarget(field)
                #expect(await target.insert("big"))
                #expect(await target.insert("blue"))
                #expect(field.attributes[kAXValueAttribute] == "Hello big blue world")
                #expect(await target.insert("👋"))
                #expect(field.attributes[kAXValueAttribute] == "Hello big blue 👋 world")
            }
        }
    }

    @Test func chunksAfterReplacedSelectionAreSpaced() async {
        let field = FakeElement(value: "Hello there", selection: CFRange(location: 6, length: 5))
        let target = makeTarget(field)
        #expect(await target.insert("world"))
        #expect(await target.insert("again"))
        #expect(field.attributes[kAXValueAttribute] == "Hello world again")
    }

    @Test func waitsForEditorThatAppliesWritesLater() async {
        let field = FakeElement()
        field.selectedTextDelay = 1
        let target = makeTarget(field)
        #expect(await target.insert("Hola"))
        field.selectedTextDelay = 2
        #expect(await target.insert("mundo"))
        #expect(field.attributes[kAXValueAttribute] == "Hola mundo")
    }

    @Test func aSlowEditorLeavesTheMainActorFree() async {
        let field = FakeElement()
        field.appliesSelectedText = false
        let target = TextTarget(element: field, currentFocus: { field }, secureInputEnabled: { false })
        let editor = Task { @MainActor in
            try await Task.sleep(for: .milliseconds(5))
            field.apply("Hola")
        }
        #expect(await target.insert("Hola"))
        _ = try? await editor.value
        #expect(field.writes.count == 1)
    }

    @Test func aRejectedWriteCannotRetargetTheFallback() async {
        let field = FakeElement(value: "Hello")
        field.rejectsSelectedText = true
        let other = FakeElement(value: "Other")
        let target = makeTarget(field, focus: { field.writes.isEmpty ? field : other })
        #expect(!(await target.insert("world")))
        #expect(field.attributes[kAXValueAttribute] == "Hello")
        #expect(other.writes.isEmpty)
    }

    @Test func cancellingAnUnconfirmedEditCannotSendAnotherChunk() async throws {
        let field = FakeElement()
        field.appliesSelectedText = false
        let target = TextTarget(element: field, currentFocus: { field }, secureInputEnabled: { false })
        let first = Task { await target.insert("one") }
        try await Task.sleep(for: .milliseconds(5))
        #expect(!(await target.insert("two")))
        first.cancel()
        #expect(!(await first.value))
        #expect(!(await target.insert("three")))
        #expect(field.writes.count == 1)
    }

    @Test func aFieldThatExposesOnlyItsCaretStillGetsSpaces() async {
        let field = FakeElement()
        field.concealsValue = true
        let target = makeTarget(field)
        for text in ["Hola", "otra vez", "!", "¿Qué tal?"] {
            #expect(await target.insert(text))
        }
        #expect(field.attributes[kAXValueAttribute] == "Hola otra vez! ¿Qué tal?")
    }

    @Test func refusesChunkAfterCaretOrTextMoves() async {
        await forBothMethods("") { field in
            let target = makeTarget(field)
            #expect(await target.insert("Hola"))
            field.selection = CFRange(location: 0, length: 0)
            #expect(!(await target.insert("mundo")))
            field.selection = CFRange(location: 4, length: 0)
            #expect(await target.insert("mundo"))
            // The user types in the field during recording.
            field.attributes[kAXValueAttribute] = "Hola mundo!"
            field.selection = CFRange(location: 11, length: 0)
            #expect(!(await target.insert("adiós")))
            #expect(field.attributes[kAXValueAttribute] == "Hola mundo!")
        }
    }

    @Test func refusesChunkAfterFocusOrSecureInputChanges() async {
        let field = FakeElement()
        let other = FakeElement()
        var focused: FakeElement? = field
        var secure = false
        let target = makeTarget(field, focus: { focused }, secureInput: { secure })
        #expect(await target.insert("one"))
        focused = other
        #expect(!(await target.insert("two")))
        focused = field
        secure = true
        #expect(!(await target.insert("two")))
        secure = false
        #expect(await target.insert("two"))
        #expect(field.attributes[kAXValueAttribute] == "one two")
        #expect(other.writes.isEmpty)
    }

    @Test func stopsAfterWriteThatAppliesTooLate() async {
        let field = FakeElement(value: "ab")
        field.appliesSelectedText = false
        let target = makeTarget(field)
        #expect(!(await target.insert("x")))
        // The app applies the first write late. A retry must not write it again.
        field.apply(" x")
        #expect(!(await target.insert("x")))
        #expect(!(await target.insert("y")))
        #expect(field.attributes[kAXValueAttribute] == "ab x")
        #expect(field.writes == [kAXSelectedTextAttribute])
    }

    @Test func stopsWhenAppPutsTextSomewhereElse() async {
        // The value changes, but the caret does not follow the text.
        let field = FakeElement(value: "ab")
        field.movesCaret = false
        let target = makeTarget(field)
        #expect(await target.insert("x"))
        #expect(!(await target.insert("y")))
        #expect(field.attributes[kAXValueAttribute] == "ab x")
        #expect(field.writes == [kAXSelectedTextAttribute])
    }

    @Test func spacingRules() {
        let caret = NSRange(location: 2, length: 0)
        #expect(TextTarget.spaced("x", in: "ab", at: caret) == " x")
        #expect(TextTarget.spaced(".", in: "ab", at: caret) == ".")
        #expect(TextTarget.spaced("x", in: "a ", at: caret) == "x")
        #expect(TextTarget.spaced("x", in: "", at: NSRange(location: 0, length: 0)) == "x")
        #expect(TextTarget.spaced(" x", in: "ab", at: caret) == " x")
        #expect(TextTarget.spaced("x", in: "ab", at: NSRange(location: 0, length: 2)) == "x")
        #expect(TextTarget.spaced("x", in: "ab", at: nil) == "x")
        #expect(TextTarget.spaced("x", in: "a👋b", at: NSRange(location: 1, length: 0)) == " x")
        #expect(TextTarget.text("a\u{A0}x", endsAt: 3, with: " x"))
        #expect(!TextTarget.text("ab", endsAt: 2, with: "abc"))
    }

    @Test func fallsBackToValueWhenSelectedTextIsNotSettable() async {
        let field = FakeElement(value: "a👋xb", selection: CFRange(location: 3, length: 1))
        field.settable.remove(kAXSelectedTextAttribute)
        #expect(await makeTarget(field).insert("Ü"))
        #expect(field.attributes[kAXValueAttribute] == "a👋Üb")
        #expect(field.selection?.location == 4)
        #expect(field.writes == [kAXValueAttribute])
    }

    @Test func fallsBackToValueWhenSelectedTextWriteFails() async {
        let field = FakeElement(value: "axb", selection: CFRange(location: 1, length: 1))
        field.rejectsSelectedText = true
        #expect(await makeTarget(field).insert("-"))
        #expect(field.attributes[kAXValueAttribute] == "a-b")
    }

    @Test func reportsFailureWithoutSecondWriteWhenAppIgnoresSelectedText() async {
        let field = FakeElement(value: "ab")
        field.appliesSelectedText = false
        #expect(!(await makeTarget(field).insert("x")))
        #expect(field.attributes[kAXValueAttribute] == "ab")
        #expect(field.writes == [kAXSelectedTextAttribute])
    }

    @Test func rejectsSecureFields() async {
        let byRole = FakeElement()
        byRole.attributes[kAXRoleAttribute] = kAXSecureTextFieldSubrole
        let bySubrole = FakeElement()
        bySubrole.attributes[kAXSubroleAttribute] = kAXSecureTextFieldSubrole
        for field in [byRole, bySubrole] {
            #expect(!(await makeTarget(field).insert("secret")))
            #expect(field.writes.isEmpty)
        }
    }

    @Test func rejectsWhenSecureInputIsOn() async {
        let field = FakeElement()
        #expect(!(await makeTarget(field, secureInput: { true }).insert("x")))
        #expect(field.writes.isEmpty)
    }

    @Test func rejectsMovedCursorForBothInsertionMethods() async {
        for selectedText in [true, false] {
            let field = FakeElement(value: "abcd")
            if !selectedText { field.settable.remove(kAXSelectedTextAttribute) }
            let target = makeTarget(field)
            field.selection = CFRange(location: 0, length: 1)
            #expect(!(await target.insert("x")))
            #expect(field.writes.isEmpty)
        }
    }

    @Test func doesNotOverwriteRichTextWhenSelectionIsReadOnly() async {
        let field = FakeElement(value: "title")
        field.attributes[kAXRoleAttribute] = kAXTextAreaRole
        field.settable.remove(kAXSelectedTextAttribute)
        #expect(!(await makeTarget(field).insert("x")))
        #expect(field.writes.isEmpty)
    }

    @Test func rejectsChangedOrMissingFocus() async {
        let field = FakeElement()
        let other = FakeElement()
        #expect(!(await makeTarget(field, focus: { other }).insert("x")))
        #expect(!(await makeTarget(field, focus: { nil }).insert("x")))
        #expect(field.writes.isEmpty && other.writes.isEmpty)
    }

    @Test func rejectsReadOnlyElementsAndEmptyText() async {
        let readOnly = FakeElement(value: "label")
        readOnly.settable = []
        #expect(!makeTarget(readOnly).isUsable(readOnly))
        #expect(!(await makeTarget(readOnly).insert("x")))

        let field = FakeElement()
        #expect(!(await makeTarget(field).insert("")))
        #expect(field.writes.isEmpty)
    }

    @Test func rejectsControlCharactersForBothInsertionMethods() async {
        for selectedText in [true, false] {
            let field = FakeElement()
            if !selectedText { field.settable.remove(kAXSelectedTextAttribute) }
            for text in ["send\r", "send\n", "tab\t", "escape\u{1B}"] {
                #expect(!(await makeTarget(field).insert(text)))
            }
            #expect(field.writes.isEmpty)
        }
    }

    @Test func replacingUsesUTF16Offsets() {
        #expect(TextTarget.replacing(CFRange(location: 2, length: 0), in: "👋", with: "x")?.value == "👋x")
        #expect(TextTarget.replacing(CFRange(location: 0, length: 2), in: "👋!", with: "hi")?.value == "hi!")
        #expect(TextTarget.replacing(CFRange(location: 0, length: 2), in: "👋!", with: "hi")?.caret == 2)
        // Half of a surrogate pair and out-of-range values are refused.
        #expect(TextTarget.replacing(CFRange(location: 1, length: 0), in: "👋", with: "x") == nil)
        #expect(TextTarget.replacing(CFRange(location: 3, length: 0), in: "ab", with: "x") == nil)
        #expect(TextTarget.replacing(CFRange(location: -1, length: 0), in: "ab", with: "x") == nil)
    }
}

// MARK: - Real Accessibility against an isolated scratch app

/// Opt-in: it compiles and opens a small window for a few seconds. It reads the
/// scratch app's own focus, so it does not need to take keyboard focus.
/// Run with `COMILLA_AX_TESTS=1 swift test`. It needs Accessibility access
/// for the test runner and changes no TCC settings.
private nonisolated let axTestsEnabled = ProcessInfo.processInfo.environment["COMILLA_AX_TESTS"] == "1"

private let scratchAppSource = """
import AppKit
let secure = CommandLine.arguments.dropFirst().first == "secure"
let app = NSApplication.shared
app.setActivationPolicy(.accessory)
let window = NSWindow(contentRect: NSRect(x: 200, y: 200, width: 320, height: 80),
                      styleMask: [.titled], backing: .buffered, defer: false)
let field = secure ? NSSecureTextField(frame: NSRect(x: 20, y: 25, width: 280, height: 24))
                   : NSTextField(frame: NSRect(x: 20, y: 25, width: 280, height: 24))
field.stringValue = "Hello there"
window.contentView?.addSubview(field)
// A second plain field in the same window. Cocoa shares one field editor
// between them, so this checks that a focus move is still detected.
let other = NSTextField(frame: NSRect(x: 20, y: 50, width: 280, height: 24))
other.stringValue = "Other"
window.contentView?.addSubview(other)
window.makeKeyAndOrderFront(nil)
window.makeFirstResponder(field)
field.currentEditor()?.selectedRange = NSRange(location: 6, length: 5)
app.run()
"""

@MainActor
@Suite(.serialized, .enabled(if: axTestsEnabled && AXIsProcessTrusted()))
struct TextTargetAccessibilityTests {
    private static func buildScratchApp() throws -> URL {
        // Keep scratch files inside the package build folder.
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let dir = root.appendingPathComponent(".build/axwork/\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let source = dir.appendingPathComponent("main.swift")
        let binary = dir.appendingPathComponent("ScratchField")
        try scratchAppSource.write(to: source, atomically: true, encoding: .utf8)
        let swiftc = Process()
        swiftc.executableURL = URL(fileURLWithPath: "/usr/bin/xcrun")
        swiftc.arguments = ["swiftc", source.path, "-o", binary.path]
        try swiftc.run()
        swiftc.waitUntilExit()
        try #require(swiftc.terminationStatus == 0)
        return binary
    }

    /// Launches the scratch app and returns a focus source for its own focused element.
    private static func launch(_ binary: URL, _ arguments: [String]) async throws -> (Process, () -> (any TextElement)?) {
        let process = Process()
        process.executableURL = binary
        process.arguments = arguments
        try process.run()
        let app = AXUIElementCreateApplication(process.processIdentifier)
        // The scratch app is never activated, so it does not take focus from the
        // user. Its own focused element is then the app itself. Look in its
        // window for the element that has focus.
        let focus: () -> (any TextElement)? = {
            if let focused = AXTextElement.focused(in: app), focused.string(kAXRoleAttribute) != kAXApplicationRole {
                return focused
            }
            return focusedDescendant(of: app).map(AXTextElement.init)
        }
        for _ in 0..<50 where focus()?.string(kAXRoleAttribute) == nil {
            try await Task.sleep(for: .milliseconds(100))
        }
        return (process, focus)
    }

    private static func focusedDescendant(of element: AXUIElement, depth: Int = 0) -> AXUIElement? {
        guard depth < 6 else { return nil }
        for child in children(of: element) ?? [] {
            var value: CFTypeRef?
            if AXUIElementCopyAttributeValue(child, kAXFocusedAttribute as CFString, &value) == .success,
               (value as? Bool) == true {
                return child
            }
            if let found = focusedDescendant(of: child, depth: depth + 1) { return found }
        }
        return nil
    }

    private static func child(of process: Process, _ attribute: String) -> AXUIElement? {
        var value: CFTypeRef?
        let app = AXUIElementCreateApplication(process.processIdentifier)
        guard AXUIElementCopyAttributeValue(app, attribute as CFString, &value) == .success else { return nil }
        return (value as! AXUIElement)
    }

    private static func children(of element: AXUIElement) -> [AXUIElement]? {
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, kAXChildrenAttribute as CFString, &value) == .success else { return nil }
        return value as? [AXUIElement]
    }

    private static func string(_ element: AXUIElement, _ attribute: String) -> String? {
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, attribute as CFString, &value) == .success else { return nil }
        return value as? String
    }

    @Test func insertsIntoFocusedFieldAndRejectsSecureField() async throws {
        let binary = try Self.buildScratchApp()
        defer { try? FileManager.default.removeItem(at: binary.deletingLastPathComponent()) }

        let (plain, focus) = try await Self.launch(binary, [])
        defer { plain.terminate() }
        let target = try #require(await TextTarget.capture(using: focus))
        #expect(await target.insert("world"))
        let value = focus()?.string(kAXValueAttribute)
        #expect(value == "Hello world", "got \(String(describing: value))")
        // Later chunks go to the same target, after the earlier one.
        #expect(await target.insert("¿Qué tal?"))
        #expect(await target.insert("Fine"))
        #expect(focus()?.string(kAXValueAttribute) == "Hello world ¿Qué tal? Fine")
        // Mid-field: put the caret after "Hello" and dictate two chunks.
        let field = try #require(focus())
        #expect(field.set(kAXSelectedTextRangeAttribute, range: CFRange(location: 5, length: 0)))
        let middle = try #require(await TextTarget.capture(using: focus))
        #expect(await middle.insert("big"))
        #expect(await middle.insert("blue"))
        #expect(focus()?.string(kAXValueAttribute) == "Hello big blue world ¿Qué tal? Fine")
        // The user moves the caret. The target must refuse.
        #expect(field.set(kAXSelectedTextRangeAttribute, range: CFRange(location: 0, length: 0)))
        #expect(!(await middle.insert("again")))

        // Move focus to the sibling field. The captured target must refuse.
        let window = try #require(Self.child(of: plain, kAXFocusedWindowAttribute))
        let children = try #require(Self.children(of: window))
        let sibling = try #require(children.first { Self.string($0, kAXValueAttribute) == "Other" })
        #expect(AXUIElementSetAttributeValue(sibling, kAXFocusedAttribute as CFString, kCFBooleanTrue) == .success)
        #expect(focus()?.string(kAXValueAttribute) == "Other")
        #expect(!(await target.insert("again")))
        #expect(Self.string(sibling, kAXValueAttribute) == "Other")

        plain.terminate()
        plain.waitUntilExit()
        // The original app is gone, so an insert must fail.
        #expect(!(await target.insert("again")))

        let (secure, secureFocus) = try await Self.launch(binary, ["secure"])
        defer { secure.terminate() }
        #expect(secureFocus()?.string(kAXSubroleAttribute) == kAXSecureTextFieldSubrole)
        #expect(await TextTarget.capture(using: secureFocus) == nil)
    }
}
