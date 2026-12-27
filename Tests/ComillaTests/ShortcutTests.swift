import AppKit
import Carbon.HIToolbox
import Foundation
import Testing
@testable import Comilla

/// Sends a synthetic hot key event through the real Carbon dispatch path.
/// This needs no Accessibility or Input Monitoring permission.
@discardableResult
private func sendHotKey(_ id: EventHotKeyID, kind: Int) -> OSStatus {
    var event: EventRef?
    let created = CreateEvent(nil, OSType(kEventClassKeyboard), UInt32(kind), 0, EventAttributes(kEventAttributeNone), &event)
    guard created == noErr, let event else { return created }
    defer { ReleaseEvent(event) }
    var id = id
    SetEventParameter(
        event,
        EventParamName(kEventParamDirectObject),
        EventParamType(typeEventHotKeyID),
        MemoryLayout<EventHotKeyID>.size,
        &id
    )
    return SendEventToEventTarget(event, GetApplicationEventTarget())
}

@MainActor
@Suite(.serialized)
struct ShortcutTests {
    @Test func controlAndCommandEachToggleOnceAndCanBeReleasedSeparately() throws {
        var calls: [Shortcut.Slot] = []
        let control = Shortcut(.primary)
        let command = Shortcut(.secondary)
        try control.register { calls.append(.primary) }
        try command.register { calls.append(.secondary) }
        let first = try #require(control.hotKeyID)
        let second = try #require(command.hotKeyID)
        for id in [first, second] {
            sendHotKey(id, kind: kEventHotKeyPressed)
            sendHotKey(id, kind: kEventHotKeyPressed)
            sendHotKey(id, kind: kEventHotKeyReleased)
        }
        command.unregister()
        #expect(control.isRegistered && !command.isRegistered)
        #expect(sendHotKey(second, kind: kEventHotKeyPressed) == OSStatus(eventNotHandledErr))
        sendHotKey(first, kind: kEventHotKeyPressed)
        #expect(calls == [.primary, .secondary, .primary])
    }

    @Test func shortcutStartsWithoutOpeningTheWindowOrAskingForAnotherField() {
        let state = Dictation()
        var opened = false
        var choseField = false
        state.openWindow = { opened = true }
        state.chooseField = { choseField = true }
        state.toggle()
        #expect(state.phase == .starting)
        #expect(!opened && !choseField)
        // Stop synchronously before the camera starts.
        state.toggle()
        #expect(state.phase == .idle)
        state.startFromWindow()
        #expect(state.phase == .waiting && choseField)
        state.cancel()
    }

    @Test func registerAndUnregisterToggleState() throws {
        let shortcut = Shortcut()
        #expect(!shortcut.isRegistered)
        try shortcut.register {}
        #expect(shortcut.isRegistered)
        shortcut.unregister()
        shortcut.unregister()
        #expect(!shortcut.isRegistered)
    }

    @Test func pressTriggersOncePerPress() throws {
        var count = 0
        let registration = try HotKeyRegistration(keyCode: UInt32(kVK_ANSI_P), modifiers: UInt32(cmdKey)) { count += 1 }

        #expect(sendHotKey(registration.hotKeyID, kind: kEventHotKeyPressed) == noErr)
        #expect(count == 1)
        // A held key must not trigger again.
        sendHotKey(registration.hotKeyID, kind: kEventHotKeyPressed)
        #expect(count == 1)
        sendHotKey(registration.hotKeyID, kind: kEventHotKeyReleased)
        sendHotKey(registration.hotKeyID, kind: kEventHotKeyPressed)
        #expect(count == 2)
    }

    @Test func ignoresOtherHotKeys() throws {
        var count = 0
        let registration = try HotKeyRegistration(keyCode: UInt32(kVK_ANSI_P), modifiers: UInt32(cmdKey)) { count += 1 }
        let other = EventHotKeyID(signature: registration.hotKeyID.signature, id: registration.hotKeyID.id &+ 1000)
        #expect(sendHotKey(other, kind: kEventHotKeyPressed) == OSStatus(eventNotHandledErr))
        #expect(count == 0)
    }

    @Test func releasingRegistrationStopsEvents() throws {
        var count = 0
        var registration: HotKeyRegistration? = try HotKeyRegistration(
            keyCode: UInt32(kVK_ANSI_P), modifiers: UInt32(cmdKey)
        ) { count += 1 }
        let id = registration!.hotKeyID
        registration = nil
        #expect(sendHotKey(id, kind: kEventHotKeyPressed) == OSStatus(eventNotHandledErr))
        #expect(count == 0)
    }

    @Test func actionCanUnregisterItself() throws {
        let shortcut = Shortcut()
        var count = 0
        try shortcut.register {
            count += 1
            shortcut.unregister()
        }
        let id = try #require(shortcut.hotKeyID)
        #expect(sendHotKey(id, kind: kEventHotKeyPressed) == noErr)
        #expect(count == 1)
        #expect(!shortcut.isRegistered)
        #expect(sendHotKey(id, kind: kEventHotKeyPressed) == OSStatus(eventNotHandledErr))
        #expect(count == 1)
    }

    @Test func registerAgainReplacesAction() throws {
        let shortcut = Shortcut()
        var calls: [String] = []
        try shortcut.register { calls.append("first") }
        let firstID = try #require(shortcut.hotKeyID)
        try shortcut.register { calls.append("second") }
        let secondID = try #require(shortcut.hotKeyID)
        sendHotKey(firstID, kind: kEventHotKeyPressed)
        sendHotKey(secondID, kind: kEventHotKeyPressed)
        #expect(calls == ["second"])
        shortcut.unregister()
    }

    @Test func defaultLabelsMatchLegacyShortcuts() {
        #expect(KeyStroke.controlP.label == "Ctrl P")
        #expect(KeyStroke.commandP.label == "⌘P")
        #expect(Shortcut(.primary).label == "Ctrl P")
        #expect(Shortcut(.secondary).label == "⌘P")
    }

    @Test func rejectsBarePrintableKeysAndSlotConflicts() {
        let bare = KeyStroke(modifiers: 0, keyCode: UInt32(kVK_ANSI_P))
        #expect(bare.validated(against: nil) == .missingModifier)
        #expect(KeyStroke.controlP.validated(against: .controlP) == .conflict)
        #expect(KeyStroke.controlP.validated(against: .commandP) == .ok)
        let function = KeyStroke(modifiers: 0, keyCode: UInt32(kVK_F8))
        #expect(function.validated(against: nil) == .ok)
        #expect(KeyStroke.fromKeyDown(keyCode: UInt16(kVK_Escape), flags: []) == nil)
        #expect(KeyStroke.fromKeyDown(keyCode: UInt16(kVK_ANSI_P), flags: .control) == .controlP)
    }

    @Test func roundTripsThroughUserDefaultsAndJSON() throws {
        let suite = "shortcut-\(UUID())"
        let defaults = try #require(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        KeyStroke.controlP.save(to: defaults, key: KeyStroke.primaryPreference)
        #expect(KeyStroke.load(from: defaults, key: KeyStroke.primaryPreference) == .controlP)
        let data = try JSONEncoder().encode(KeyStroke.commandP)
        #expect(try JSONDecoder().decode(KeyStroke.self, from: data) == .commandP)
        let (primary, secondary) = KeyStroke.resolved(
            primary: KeyStroke(modifiers: 0, keyCode: UInt32(kVK_ANSI_A)),
            secondary: .controlP
        )
        #expect(primary == .controlP && secondary == .commandP)
    }

    @Test func assigningANewStrokeReregistersTheHotKey() throws {
        let suite = "shortcut-assign-\(UUID())"
        let defaults = try #require(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let state = Dictation(defaults: defaults)
        let primary = state.shortcuts[0]
        state.setShortcut(primary, enabled: true)
        let oldID = try #require(primary.hotKeyID)
        let next = KeyStroke(modifiers: UInt32(optionKey), keyCode: UInt32(kVK_ANSI_D))
        #expect(state.assign(next, to: primary) == .ok)
        #expect(state.phase == .idle)
        #expect(primary.stroke == next)
        #expect(KeyStroke.load(from: defaults, key: KeyStroke.primaryPreference) == next)
        let newID = try #require(primary.hotKeyID)
        #expect(newID.id != oldID.id)
        #expect(sendHotKey(oldID, kind: kEventHotKeyPressed) == OSStatus(eventNotHandledErr))
        #expect(state.phase == .idle)
        sendHotKey(newID, kind: kEventHotKeyPressed)
        #expect(state.phase == .starting)
        state.cancel()
        state.setShortcut(primary, enabled: false)
    }

    @Test func assigningShortcutDuringDictationLeavesPhaseAlone() throws {
        let suite = "shortcut-phase-\(UUID())"
        let defaults = try #require(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let state = Dictation(defaults: defaults)
        let primary = state.shortcuts[0]
        state.setShortcut(primary, enabled: true)
        state.toggle()
        #expect(state.phase == .starting)
        let next = KeyStroke(modifiers: UInt32(optionKey), keyCode: UInt32(kVK_ANSI_A))
        #expect(state.assign(next, to: primary) == .ok)
        #expect(state.phase == .starting)
        #expect(primary.isRegistered)
        state.cancel()
        state.setShortcut(primary, enabled: false)
    }

    @Test func assignRejectsConflictsAndRestorePutsDefaultsBack() throws {
        let suite = "shortcut-restore-\(UUID())"
        let defaults = try #require(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let state = Dictation(defaults: defaults)
        let primary = state.shortcuts[0]
        let secondary = state.shortcuts[1]
        state.setShortcut(primary, enabled: true)
        #expect(state.assign(secondary.stroke, to: primary) == .conflict)
        #expect(primary.stroke == .controlP)
        let custom = KeyStroke(modifiers: UInt32(cmdKey | shiftKey), keyCode: UInt32(kVK_ANSI_D))
        #expect(state.assign(custom, to: primary) == .ok)
        #expect(state.assign(KeyStroke(modifiers: 0, keyCode: UInt32(kVK_ANSI_A)), to: secondary) == .missingModifier)
        state.restoreDefaultShortcuts()
        #expect(primary.stroke == .controlP && secondary.stroke == .commandP)
        #expect(KeyStroke.load(from: defaults, key: KeyStroke.primaryPreference) == .controlP)
        #expect(KeyStroke.load(from: defaults, key: KeyStroke.secondaryPreference) == .commandP)
        #expect(primary.isRegistered)
        state.setShortcut(primary, enabled: false)
    }
}
