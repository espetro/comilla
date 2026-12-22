//! The shell's `TextInserter` over `crates/insert`: capture the field when dictation starts,
//! then write into that field only.

use comilla_insert::{InsertFailure, InsertTarget, TextInserter as PlatformInserter};

use crate::backends::{FrontmostApp, InsertOutcome, TextInserter};

/// The frontmost app: process id, display name and bundle identifier.
type Frontmost = fn() -> Option<FrontmostApp>;

pub struct CapturedInserter<I: PlatformInserter> {
    inner: I,
    /// `None` where the platform has no frontmost-app query; the inserter then finds the
    /// focused field itself and must skip Comilla's own.
    frontmost: Option<Frontmost>,
    /// Set between `begin` and `release`, including a failed capture: text must not land in
    /// a field the user moved to later.
    target: Option<Result<I::Target, InsertFailure>>,
}

impl<I: PlatformInserter> CapturedInserter<I> {
    pub fn new(inner: I, frontmost: Frontmost) -> Self {
        Self {
            inner,
            frontmost: Some(frontmost),
            target: None,
        }
    }

    #[cfg(any(target_os = "linux", test))]
    fn unhinted(inner: I) -> Self {
        Self {
            inner,
            frontmost: None,
            target: None,
        }
    }

    fn capture(&self) -> Result<I::Target, InsertFailure> {
        let Some(frontmost) = self.frontmost else {
            return self.inner.capture();
        };
        match frontmost() {
            // Never type into Comilla itself.
            Some(app) if u32::try_from(app.pid) != Ok(std::process::id()) => {
                self.inner.capture_in_pid(app.pid)
            }
            _ => Err(InsertFailure::NoField),
        }
    }
}

impl<I: PlatformInserter> TextInserter for CapturedInserter<I> {
    fn has_access(&self) -> bool {
        self.inner.access().granted()
    }

    fn frontmost_app(&self) -> Option<FrontmostApp> {
        (self.frontmost?)()
            .filter(|app| u32::try_from(app.pid) != Ok(std::process::id()))
    }

    fn begin(&mut self) -> bool {
        let captured = self.capture();
        let found = captured.is_ok();
        self.target = Some(captured);
        found
    }

    fn release(&mut self) {
        self.target = None;
    }

    fn insert_text(&mut self, text: &str) -> InsertOutcome {
        let mut fresh;
        let target = match &mut self.target {
            Some(target) => target,
            None => {
                fresh = self.capture();
                &mut fresh
            }
        };
        let failure = match target {
            Ok(target) => match target.insert(text) {
                comilla_insert::InsertOutcome::Inserted => return InsertOutcome::Inserted,
                comilla_insert::InsertOutcome::Pending(failure) => failure,
            },
            Err(failure) => *failure,
        };
        eprintln!("insert: {failure}");
        match failure {
            InsertFailure::NoAccess => InsertOutcome::NoAccess,
            InsertFailure::NoField => InsertOutcome::NoField,
            InsertFailure::Rejected | InsertFailure::RejectedSecure => InsertOutcome::Rejected,
        }
    }
}

#[cfg(target_os = "macos")]
pub fn mac() -> CapturedInserter<comilla_insert::MacInserter> {
    CapturedInserter::new(comilla_insert::MacInserter::new(), || {
        let app = objc2_app_kit::NSWorkspace::sharedWorkspace().frontmostApplication()?;
        Some(FrontmostApp {
            pid: app.processIdentifier(),
            name: app.localizedName().map(|name| name.to_string()),
            bundle_id: app.bundleIdentifier().map(|id| id.to_string()),
        })
    })
}

#[cfg(target_os = "windows")]
pub fn windows() -> CapturedInserter<comilla_insert::WindowsInserter> {
    CapturedInserter::new(comilla_insert::WindowsInserter::new(), windows_frontmost)
}

#[cfg(target_os = "windows")]
fn windows_frontmost() -> Option<(i32, Option<String>)> {
    use windows::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowThreadProcessId};

    let mut pid = 0u32;
    // SAFETY: a null window handle is allowed and leaves `pid` at zero; `pid`
    // outlives the call.
    unsafe { GetWindowThreadProcessId(GetForegroundWindow(), Some(&mut pid)) };
    i32::try_from(pid)
        .ok()
        .filter(|&pid| pid != 0)
        .map(|pid| FrontmostApp {
            pid,
            name: None,
            bundle_id: None,
        })
}

/// X11 and Wayland share no frontmost-app query, and AT-SPI already knows which field has
/// focus (excluding this process), so there is no pid hint.
#[cfg(target_os = "linux")]
pub fn linux() -> CapturedInserter<comilla_insert::AtSpiInserter> {
    CapturedInserter::unhinted(comilla_insert::AtSpiInserter::new())
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::rc::Rc;

    use comilla_insert::AccessState;

    use super::*;

    /// Each capture is a new field; writes record which one they reached.
    #[derive(Default)]
    struct Fake {
        captures: RefCell<u32>,
        writes: Rc<RefCell<Vec<(u32, String)>>>,
        fail: RefCell<Option<InsertFailure>>,
    }

    struct Field(u32, Rc<RefCell<Vec<(u32, String)>>>);

    impl InsertTarget for Field {
        fn insert(&mut self, text: &str) -> comilla_insert::InsertOutcome {
            self.1.borrow_mut().push((self.0, text.into()));
            comilla_insert::InsertOutcome::Inserted
        }
    }

    impl PlatformInserter for Fake {
        type Target = Field;

        fn access(&self) -> AccessState {
            AccessState::Granted
        }

        fn capture(&self) -> Result<Field, InsertFailure> {
            self.capture_in_pid(1)
        }

        fn capture_in_pid(&self, _: i32) -> Result<Field, InsertFailure> {
            if let Some(failure) = *self.fail.borrow() {
                return Err(failure);
            }
            *self.captures.borrow_mut() += 1;
            Ok(Field(*self.captures.borrow(), self.writes.clone()))
        }
    }

    fn other_app() -> Option<FrontmostApp> {
        Some(FrontmostApp {
            pid: 1,
            name: Some("Notes".into()),
            bundle_id: Some("com.example.notes".into()),
        })
    }

    #[test]
    fn text_goes_to_the_field_captured_at_the_start() {
        let fake = Fake::default();
        let writes = fake.writes.clone();
        let mut inserter = CapturedInserter::new(fake, other_app);
        inserter.begin();
        assert_eq!(inserter.insert_text("a"), InsertOutcome::Inserted);
        assert_eq!(inserter.insert_text("b"), InsertOutcome::Inserted);
        inserter.release();
        assert_eq!(inserter.insert_text("c"), InsertOutcome::Inserted);
        assert_eq!(
            *writes.borrow(),
            [(1, "a".into()), (1, "b".into()), (2, "c".into())]
        );
    }

    #[test]
    fn a_failed_capture_is_not_retried_elsewhere() {
        let fake = Fake::default();
        *fake.fail.borrow_mut() = Some(InsertFailure::RejectedSecure);
        let mut inserter = CapturedInserter::new(fake, other_app);
        inserter.begin();
        *inserter.inner.fail.borrow_mut() = None;
        assert_eq!(inserter.insert_text("a"), InsertOutcome::Rejected);
        assert!(inserter.inner.writes.borrow().is_empty());
    }

    #[test]
    fn comilla_never_types_into_itself() {
        let mut inserter = CapturedInserter::new(Fake::default(), || {
            Some(FrontmostApp {
                pid: i32::try_from(std::process::id()).unwrap(),
                name: None,
                bundle_id: None,
            })
        });
        assert_eq!(inserter.insert_text("a"), InsertOutcome::NoField);
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn windows_frontmost_is_callable() {
        let _ = super::windows_frontmost();
    }

    #[test]
    fn without_a_frontmost_query_the_inserter_finds_the_field() {
        let fake = Fake::default();
        let writes = fake.writes.clone();
        let mut inserter = CapturedInserter::unhinted(fake);
        assert_eq!(inserter.frontmost_app(), None);
        inserter.begin();
        assert_eq!(inserter.insert_text("a"), InsertOutcome::Inserted);
        assert_eq!(inserter.insert_text("b"), InsertOutcome::Inserted);
        assert_eq!(*writes.borrow(), [(1, "a".into()), (1, "b".into())]);
    }
}
