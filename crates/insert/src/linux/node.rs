//! [`AtSpiNode`] over D-Bus proxies, and the search for the focused element.

use std::cell::RefCell;
use std::rc::Rc;
use std::time::{Duration, Instant};

use atspi::proxy::accessible::AccessibleProxy;
use atspi::proxy::application::ApplicationProxy;
use atspi::proxy::bus::BusProxy;
use atspi::proxy::device_event_controller::{DeviceEventControllerProxy, KeySynthType};
use atspi::proxy::editable_text::EditableTextProxy;
use atspi::proxy::text::TextProxy;
use atspi::{Interface, ObjectRefOwned, Role, State};
use zbus::block_on;
use zbus::proxy::{Builder, CacheProperties, Defaults};

use crate::atspi_policy::{can_synthesize_keys, AtSpiNode, Facts, Kind, Wrote};

/// Longest wait for one reply, so a hung app cannot hang dictation.
const CALL_TIMEOUT: Duration = Duration::from_millis(500);
/// Bounds on one search for the focused element.
const MAX_NODES: usize = 3_000;
const SEARCH_TIMEOUT: Duration = Duration::from_secs(2);
/// Longest text read for caret offsets. Past this the caret is unknown.
const MAX_CHARS: i32 = 1_000_000;

#[derive(Clone, PartialEq, Eq)]
struct Address {
    name: String,
    path: String,
}

impl Address {
    fn from_ref(object: &ObjectRefOwned) -> Option<Self> {
        if object.is_null() {
            return None;
        }
        Some(Self {
            name: object.name_as_str()?.to_string(),
            path: object.path_as_str().to_string(),
        })
    }
}

/// A connection to the accessibility bus.
pub(super) struct Bus {
    connection: zbus::Connection,
    can_type: bool,
    /// The window and element of the last search, checked before the next one.
    last: RefCell<Option<(Address, BusNode)>>,
}

impl Bus {
    pub(super) fn connect() -> Option<Rc<Self>> {
        let connection = block_on(async {
            let session = zbus::Connection::session().await?;
            let address = BusProxy::new(&session).await?.get_address().await?;
            zbus::connection::Builder::address(address.as_str())?
                .method_timeout(CALL_TIMEOUT)
                .build()
                .await
        })
        .ok()?;
        let env = |name| std::env::var(name).ok();
        Some(Rc::new(Self {
            connection,
            can_type: can_synthesize_keys(
                env("XDG_SESSION_TYPE").as_deref(),
                env("WAYLAND_DISPLAY").as_deref(),
                env("DISPLAY").as_deref(),
            ),
            last: RefCell::new(None),
        }))
    }

    async fn proxy<'a, T>(&self, address: &Address) -> Option<T>
    where
        T: From<zbus::Proxy<'a>> + Defaults,
    {
        Builder::<T>::new(&self.connection)
            .destination(address.name.clone())
            .ok()?
            .path(address.path.clone())
            .ok()?
            .cache_properties(CacheProperties::No)
            .build()
            .await
            .ok()
    }

    async fn accessible(&self, address: &Address) -> Option<AccessibleProxy<'_>> {
        self.proxy(address).await
    }

    async fn has_state(&self, address: &Address, state: State) -> bool {
        match self.accessible(address).await {
            Some(proxy) => proxy.get_state().await.is_ok_and(|s| s.contains(state)),
            None => false,
        }
    }

    async fn children(&self, address: &Address) -> Vec<Address> {
        let Some(proxy) = self.accessible(address).await else {
            return Vec::new();
        };
        let children = proxy.get_children().await.unwrap_or_default();
        children.iter().filter_map(Address::from_ref).collect()
    }

    async fn process_id(&self, name: &str) -> Option<i32> {
        let dbus = zbus::fdo::DBusProxy::new(&self.connection).await.ok()?;
        let name = zbus::names::BusName::try_from(name).ok()?;
        i32::try_from(dbus.get_connection_unix_process_id(name).await.ok()?).ok()
    }

    /// The deepest focused element under `window`.
    async fn focused_under(&self, window: &Address, deadline: Instant) -> Option<Address> {
        let mut stack = vec![window.clone()];
        let mut focused = None;
        let mut visited = 0;
        while let Some(address) = stack.pop() {
            visited += 1;
            if visited > MAX_NODES || Instant::now() > deadline {
                break;
            }
            let Some(proxy) = self.accessible(&address).await else {
                continue;
            };
            let Ok(states) = proxy.get_state().await else {
                continue;
            };
            if states.contains(State::Focused) {
                // Only its descendants can be more specific.
                stack.clear();
                focused = Some(address.clone());
            }
            // Tables and lists that manage their descendants can have millions.
            if !states.contains(State::ManagesDescendants) {
                stack.extend(self.children(&address).await.into_iter().rev());
            }
        }
        focused
    }

    /// AT-SPI has no query for the focused element, so this walks the active
    /// windows. `None` if there is none, or more than one.
    async fn search(&self) -> Option<(Address, Address)> {
        let deadline = Instant::now() + SEARCH_TIMEOUT;
        let root = Address {
            name: "org.a11y.atspi.Registry".into(),
            path: "/org/a11y/atspi/accessible/root".into(),
        };
        let mut found = None;
        for app in self.children(&root).await {
            for window in self.children(&app).await {
                if Instant::now() > deadline {
                    return None;
                }
                if !self.has_state(&window, State::Active).await {
                    continue;
                }
                let Some(element) = self.focused_under(&window, deadline).await else {
                    continue;
                };
                if found.replace((window, element)).is_some() {
                    return None;
                }
            }
        }
        found
    }

    /// A browser, or an app whose toolkit cannot be read.
    async fn is_web(&self, address: &Address) -> bool {
        let toolkit = async {
            let app = self.accessible(address).await?.get_application().await;
            let app = Address::from_ref(&app.ok()?)?;
            let proxy: ApplicationProxy<'_> = self.proxy(&app).await?;
            proxy.toolkit_name().await.ok()
        };
        toolkit.await.is_none_or(|name| {
            name.eq_ignore_ascii_case("chromium") || name.eq_ignore_ascii_case("gecko")
        })
    }

    /// The focused element, unless it belongs to this process.
    pub(super) fn focused(self: &Rc<Self>) -> Option<BusNode> {
        block_on(async {
            let last = self.last.borrow().clone();
            if let Some((window, node)) = last {
                if self.has_state(&window, State::Active).await
                    && self.has_state(&node.address, State::Focused).await
                {
                    return Some(node);
                }
            }
            let (window, address) = self.search().await?;
            let pid = self.process_id(&address.name).await;
            if pid == i32::try_from(std::process::id()).ok() {
                return None;
            }
            let node = BusNode {
                web: self.is_web(&address).await,
                bus: self.clone(),
                address,
                pid,
            };
            self.last.replace(Some((window, node.clone())));
            Some(node)
        })
    }
}

fn wrote(reply: zbus::Result<bool>) -> Wrote {
    match reply {
        Ok(true) => Wrote::Yes,
        Ok(false) => Wrote::No,
        // An error reply means the call was refused, except when the bus gave
        // up waiting for one.
        Err(zbus::Error::MethodError(name, ..)) if !name.ends_with(".NoReply") => Wrote::No,
        Err(_) => Wrote::Unknown,
    }
}

#[derive(Clone)]
pub(super) struct BusNode {
    bus: Rc<Bus>,
    address: Address,
    pid: Option<i32>,
    web: bool,
}

impl BusNode {
    pub(super) fn pid(&self) -> Option<i32> {
        self.pid
    }

    async fn text_proxy(&self) -> Option<TextProxy<'_>> {
        self.bus.proxy(&self.address).await
    }

    async fn editable_proxy(&self) -> Option<EditableTextProxy<'_>> {
        self.bus.proxy(&self.address).await
    }

    async fn read_facts(&self) -> Option<Facts> {
        let proxy = self.bus.accessible(&self.address).await?;
        let kind = proxy.get_role().await.ok().map(|role| match role {
            Role::PasswordText => Kind::Password,
            Role::Terminal => Kind::Terminal,
            Role::Entry => Kind::Entry,
            Role::Text => Kind::Text,
            _ => Kind::Other,
        });
        let states = proxy.get_state().await.ok()?;
        let interfaces = proxy.get_interfaces().await.ok()?;
        let attributes = proxy.get_attributes().await.unwrap_or_default();
        Some(Facts {
            kind,
            editable: states.contains(State::Editable),
            read_only: states.contains(State::ReadOnly),
            // GTK4 sets `Sensitive` without `Enabled`.
            enabled: states.contains(State::Enabled) || states.contains(State::Sensitive),
            single_line: states.contains(State::SingleLine),
            multi_line: states.contains(State::MultiLine),
            editable_text: interfaces.contains(Interface::EditableText),
            web: self.web,
            xterm: attributes.get("class").is_some_and(|classes| {
                classes
                    .split_whitespace()
                    .any(|class| class == "xterm-helper-textarea")
            }),
            can_type: self.bus.can_type,
        })
    }
}

impl AtSpiNode for BusNode {
    fn process_id(&self) -> Option<i32> {
        self.pid
    }

    fn facts(&self) -> Facts {
        // With no role the policy treats the element as secure.
        block_on(self.read_facts()).unwrap_or(Facts {
            kind: None,
            editable: false,
            read_only: true,
            enabled: false,
            single_line: false,
            multi_line: false,
            editable_text: false,
            web: true,
            xterm: false,
            can_type: false,
        })
    }

    fn text(&self) -> Option<String> {
        block_on(async {
            let proxy = self.text_proxy().await?;
            let count = proxy.character_count().await.ok()?;
            match count {
                0 => Some(String::new()),
                1..MAX_CHARS => proxy.get_text(0, count).await.ok(),
                _ => None,
            }
        })
    }

    fn caret(&self) -> Option<i32> {
        block_on(async {
            let offset = self.text_proxy().await?.caret_offset().await.ok()?;
            (offset >= 0).then_some(offset)
        })
    }

    fn selections(&self) -> Option<Vec<(i32, i32)>> {
        block_on(async {
            let proxy = self.text_proxy().await?;
            let mut selections = Vec::new();
            for index in 0..proxy.get_nselections().await.ok()? {
                selections.push(proxy.get_selection(index).await.ok()?);
            }
            Some(selections)
        })
    }

    fn set_caret(&self, offset: i32) -> bool {
        block_on(async {
            match self.text_proxy().await {
                Some(proxy) => proxy.set_caret_offset(offset).await.unwrap_or(false),
                None => false,
            }
        })
    }

    fn insert_text(&self, offset: i32, text: &str) -> Wrote {
        // GTK3 and Qt read the length as bytes or cap at it; GTK4 ignores it.
        let Ok(length) = i32::try_from(text.len()) else {
            return Wrote::No;
        };
        block_on(async {
            match self.editable_proxy().await {
                Some(proxy) => wrote(proxy.insert_text(offset, text, length).await),
                None => Wrote::No,
            }
        })
    }

    fn delete_text(&self, start: i32, end: i32) -> bool {
        block_on(async {
            match self.editable_proxy().await {
                Some(proxy) => proxy.delete_text(start, end).await.unwrap_or(false),
                None => false,
            }
        })
    }

    fn set_contents(&self, text: &str) -> bool {
        block_on(async {
            match self.editable_proxy().await {
                Some(proxy) => proxy.set_text_contents(text).await.unwrap_or(false),
                None => false,
            }
        })
    }

    fn type_string(&self, text: &str) -> Wrote {
        block_on(async {
            let Ok(registry) = DeviceEventControllerProxy::new(&self.bus.connection).await else {
                return Wrote::No;
            };
            wrote(
                registry
                    .generate_keyboard_event(0, text, KeySynthType::String)
                    .await
                    .map(|()| true),
            )
        })
    }

    fn is_same(&self, other: &Self) -> bool {
        self.address == other.address
    }
}
