// No console window behind the app in Windows release builds.
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod backends;
mod export;
mod history;
mod live_words;
mod models;
mod personalization;
mod platform;
mod real;
mod services;
mod state;
mod store;
mod swift_prefs;
mod theme;
mod views;

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::time::{Duration, Instant};

use gpui_kit::{
    App, AppContext, Bounds, WindowBackgroundAppearance, WindowBounds, WindowKind, WindowOptions,
    KeyBinding, TitlebarOptions, Window, actions, point, px, size,
};
use gpui_kit::component::{Theme, ThemeMode};

use crate::backends::StubModelDownloader;
use crate::models::{ModelFiles, OnnxModels};
use crate::services::hotkeys::HotkeyService;
use crate::services::tray::{TrayAction, TrayService};
use crate::state::{DictationState, Phase, SetupStep};
use crate::store::LocalStore;
use crate::theme::ComillaAssets;
use crate::views::dashboard::DashboardView;
use crate::views::hud::{HUD_HEIGHT, HUD_WIDTH, HudView};

struct Services {
    tray: TrayService,
    hotkeys: HotkeyService,
    hud_shown: bool,
    last_phase: Phase,
    last_tick: Instant,
    last_word_step: Instant,
    hud_dismiss_at: Option<Instant>,
    app_active: bool,
    needs_models: bool,
}

actions!(comilla, [Quit, OpenSettings]);

fn sync_hotkeys_into_state(services: &Rc<RefCell<Services>>, state: &gpui_kit::Entity<DictationState>, cx: &mut App) {
    let capturing = {
        let s = state.read(cx);
        // Shortcuts are not registered until a model is installed.
        s.capturing_shortcut || s.model_setup.is_some()
    };
    let prefs: Vec<_> = state
        .read(cx)
        .shortcuts
        .iter()
        .map(|s| {
            let mut pref = s.pref.clone();
            pref.enabled &= !capturing;
            pref
        })
        .collect();
    let outcomes = services.borrow_mut().hotkeys.sync_all(&prefs);
    state.update(cx, |st, cx| {
        for out in outcomes {
            if let Some(slot) = st.shortcuts.iter_mut().find(|s| s.pref.id == out.id) {
                slot.conflict = out.conflict;
                slot.error = out.error;
            }
        }
        cx.notify();
    });
}

/// Follows the system appearance. `COMILLA_APPEARANCE=light|dark` forces one for checks.
fn sync_appearance(window: Option<&mut Window>, cx: &mut App) {
    match std::env::var("COMILLA_APPEARANCE").as_deref() {
        Ok("dark") => Theme::change(ThemeMode::Dark, window, cx),
        Ok("light") => Theme::change(ThemeMode::Light, window, cx),
        _ => Theme::sync_system_appearance(window, cx),
    }
    // The review editor sits on the dark result card in both appearances.
    Theme::global_mut(cx).caret = gpui_kit::rgb(theme::CORAL).into();
}

fn main() {
    // `--transcribe <video>` runs a recording through the real backends and exits.
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if let [flag, video] = args.as_slice() {
        if flag.as_os_str() == "--transcribe" {
            std::process::exit(real::transcribe(video.into()));
        }
    }
    let main_handle_slot: Rc<RefCell<Option<gpui_kit::AnyWindowHandle>>> =
        Rc::new(RefCell::new(None));

    let app = gpui_kit::application().with_assets(ComillaAssets);
    let reopen_handle = main_handle_slot.clone();
    app.on_reopen(move |cx| {
        let handle = *reopen_handle.borrow();
        if let Some(handle) = handle {
            let _ = handle.update(cx, |_, window, _| platform::show_main_window(window));
        }
    });

    app.run(move |cx: &mut App| {
            gpui_kit::component::init(cx);
            platform::set_accessory_policy();
            sync_appearance(None, cx);

            let demo = std::env::var("COMILLA_DEMO").ok();
            let store = LocalStore::load_default();
            // Stubs are for demos and debugging; the three desktop OSes use the real backends.
            let stub = demo.is_some()
                || std::env::var("COMILLA_BACKEND").is_ok_and(|v| v == "stub")
                || cfg!(not(any(
                    target_os = "macos",
                    target_os = "windows",
                    target_os = "linux"
                )));
            // Demos other than `model` pretend every model is installed and never touch disk.
            let models = match demo.as_deref() {
                None if stub => ModelFiles::load_default(),
                None => ModelFiles::onnx(OnnxModels::load_default()),
                Some("model") => ModelFiles::new(&std::env::temp_dir().join(format!(
                    "comilla-demo-{}",
                    std::process::id()
                ))),
                Some(_) => ModelFiles::preinstalled(),
            };
            let state = cx.new(|_| {
                let state = match stub {
                    true => DictationState::new(store),
                    false => real::state(store, OnnxModels::load_default()),
                };
                state
                    .with_models(models, Box::new(StubModelDownloader::from_env()))
                    .with_secure_input(platform::secure_input_enabled)
            });

            let services = Rc::new(RefCell::new(Services {
                tray: TrayService::new(),
                hotkeys: HotkeyService::new(),
                hud_shown: false,
                last_phase: Phase::Idle,
                last_tick: Instant::now(),
                last_word_step: Instant::now(),
                hud_dismiss_at: None,
                app_active: false,
                needs_models: state.read(cx).model_setup.is_some(),
            }));

            sync_hotkeys_into_state(&services, &state, cx);

            // Create main Dashboard window (402 x 493).
            let main_bounds = Bounds::centered(None, size(px(402.0), px(493.0)), cx);
            let main_state = state.clone();
            let main_services = services.clone();
            let main_view_slot: Rc<RefCell<Option<gpui_kit::Entity<DashboardView>>>> =
                Rc::new(RefCell::new(None));
            let main_view_slot_init = main_view_slot.clone();

            let main_handle_slot_init = main_handle_slot.clone();

            cx.open_window(
                WindowOptions {
                    window_bounds: Some(WindowBounds::Windowed(main_bounds)),
                    titlebar: Some(TitlebarOptions {
                        title: None,
                        appears_transparent: true,
                        traffic_light_position: Some(point(px(12.0), px(12.0))),
                    }),
                    is_resizable: false,
                    is_minimizable: false,
                    ..Default::default()
                },
                move |window, cx| {
                    *main_handle_slot_init.borrow_mut() = Some(window.window_handle());
                    window
                        .observe_window_appearance(|window, cx| {
                            sync_appearance(Some(window), cx)
                        })
                        .detach();
                    // Closing keeps the menu-bar app running, as in the Swift app.
                    let close_state = main_state.clone();
                    window.on_window_should_close(cx, move |window, cx| {
                        close_state.update(cx, |st, cx| {
                            st.interrupt();
                            cx.notify();
                        });
                        platform::hide_main_window(window);
                        false
                    });
                    let s_sync = main_state.clone();
                    let svc_sync = main_services.clone();
                    let view = cx.new(|cx| {
                        DashboardView::new(
                            main_state.clone(),
                            move |cx| {
                                sync_hotkeys_into_state(&svc_sync, &s_sync, cx);
                            },
                            |cx| cx.quit(),
                            cx,
                        )
                    });
                    view.update(cx, |v, cx| v.focus_model_setup(window, cx));
                    *main_view_slot_init.borrow_mut() = Some(view.clone());
                    view
                },
            )
            .detach();

            cx.bind_keys([
                KeyBinding::new("cmd-q", Quit, None),
                KeyBinding::new("cmd-,", OpenSettings, None),
            ]);
            cx.on_action(|_: &Quit, cx| cx.quit());
            let settings_handle = main_handle_slot.clone();
            let settings_view = main_view_slot.clone();
            cx.on_action(move |_: &OpenSettings, cx| {
                let handle = *settings_handle.borrow();
                let view = settings_view.borrow().clone();
                if let (Some(handle), Some(view)) = (handle, view) {
                    // The window is mid-dispatch here, so open the sheet on the next turn.
                    cx.defer(move |cx| {
                        let _ = handle.update(cx, |_, window, cx| {
                            view.update(cx, |v, cx| v.open_settings(window, cx));
                        });
                    });
                }
            });

            // Create borderless, non-activating, always-on-top floating HUD panel (350 x 90).
            let hud_bounds = Bounds::centered(None, size(px(HUD_WIDTH), px(HUD_HEIGHT)), cx);
            let hud_state = state.clone();
            let hud_handle_slot: Rc<RefCell<Option<gpui_kit::AnyWindowHandle>>> =
                Rc::new(RefCell::new(None));
            let hud_handle_slot_init = hud_handle_slot.clone();
            let main_handle_for_hud = main_handle_slot.clone();

            cx.open_window(
                WindowOptions {
                    window_bounds: Some(WindowBounds::Windowed(hud_bounds)),
                    titlebar: None,
                    focus: false,
                    show: false,
                    kind: WindowKind::PopUp,
                    is_movable: true,
                    is_resizable: false,
                    window_background: WindowBackgroundAppearance::Transparent,
                    ..Default::default()
                },
                move |window, cx| {
                    platform::configure_hud_window(window, HUD_WIDTH as f64, HUD_HEIGHT as f64);
                    *hud_handle_slot_init.borrow_mut() = Some(window.window_handle());
                    let main_h = main_handle_for_hud.clone();
                    cx.new(|_| {
                        HudView::new(hud_state.clone(), move |cx| {
                            if let Some(handle) = *main_h.borrow() {
                                let _ = handle.update(cx, |_, window, _| {
                                    platform::show_main_window(window);
                                });
                            }
                        })
                    })
                },
            )
            .detach();

            // `COMILLA_DEMO=model|recording|review|settings|phrases` opens one surface.
            if let Some(demo) = demo {
                match demo.as_str() {
                    "recording" => state.update(cx, |st, _| st.toggle()),
                    "review" => state.update(cx, |st, _| st.simulate_pending_review()),
                    "settings" | "phrases" => {
                        let handle = *main_handle_slot.borrow();
                        let view = main_view_slot.borrow().clone();
                        if let (Some(handle), Some(view)) = (handle, view) {
                            let _ = handle.update(cx, |_, window, cx| {
                                view.update(cx, |v, cx| {
                                    if demo == "settings" {
                                        v.open_settings(window, cx);
                                    } else {
                                        v.open_phrases(window, cx);
                                    }
                                });
                            });
                        }
                    }
                    _ => {}
                }
            }

            // The preview is polled faster than the shell, so it moves as the crops arrive.
            let preview_state = state.clone();
            cx.spawn(async move |cx| {
                let mut wait = Duration::from_millis(40);
                loop {
                    cx.background_executor().timer(wait).await;
                    cx.update(|cx| {
                        preview_state.update(cx, |st, cx| {
                            wait = st.preview_poll();
                            if st.pump_preview() {
                                cx.notify();
                            }
                            for image in st.take_retired_previews() {
                                cx.drop_image(image, None);
                            }
                        });
                    });
                }
            })
            .detach();

            // Sleep and fast user switching are flagged here and handled by the pump below.
            let asleep = Rc::new(Cell::new(false));
            let flag = asleep.clone();
            platform::observe_sleep(move || flag.set(true));

            // 100ms shell pump: polls tray menu + global hotkeys, advances recording, syncs HUD.
            let loop_services = services.clone();
            let loop_state = state.clone();
            let loop_main_handle = main_handle_slot.clone();
            let loop_main_view = main_view_slot.clone();
            let loop_hud_handle = hud_handle_slot.clone();

            cx.spawn(async move |cx| {
                loop {
                    cx.background_executor()
                        .timer(Duration::from_millis(100))
                        .await;
                    cx.update(|cx| {
                        // Before anything advances the dictation that was interrupted.
                        if asleep.replace(false) {
                            loop_state.update(cx, |st, cx| {
                                st.interrupt();
                                cx.notify();
                            });
                        }

                        // 0. Advance the model download; register shortcuts once ready.
                        let downloading = loop_state
                            .read(cx)
                            .model_setup
                            .as_ref()
                            .is_some_and(|s| s.stage.is_some());
                        if downloading {
                            let ready = loop_state.update(cx, |st, cx| {
                                cx.notify();
                                st.tick_download()
                            });
                            if ready {
                                sync_hotkeys_into_state(&loop_services, &loop_state, cx);
                            }
                        }

                        // Files copied in by hand appear without a download finishing.
                        let needs_models = loop_state.read(cx).model_setup.is_some();
                        if needs_models != loop_services.borrow().needs_models {
                            loop_services.borrow_mut().needs_models = needs_models;
                            sync_hotkeys_into_state(&loop_services, &loop_state, cx);
                        }

                        // System Settings may have granted a permission.
                        loop_state.update(cx, |st, cx| {
                            if st.tick_access_poll() {
                                cx.notify();
                            }
                        });

                        // 1. Poll global hotkeys.
                        let triggered = loop_services.borrow().hotkeys.poll_triggered();
                        if !triggered.is_empty() {
                            loop_state.update(cx, |st, cx| {
                                st.toggle();
                                cx.notify();
                            });
                        }

                        // 2. Poll tray menu actions.
                        let actions = loop_services.borrow().tray.poll_actions();
                        for action in actions {
                            match action {
                                TrayAction::ToggleDictation => {
                                    let external = !platform::is_app_active();
                                    let hide = loop_state.update(cx, |st, cx| {
                                        cx.notify();
                                        st.perform_primary(external)
                                    });
                                    let handle = *loop_main_handle.borrow();
                                    if let (true, Some(h)) = (hide, handle) {
                                        let _ = h.update(cx, |_, window, _| {
                                            platform::hide_main_window(window);
                                        });
                                    }
                                }
                                TrayAction::OpenWindow => {
                                    if let Some(h) = *loop_main_handle.borrow() {
                                        let _ = h.update(cx, |_, window, _| {
                                            platform::show_main_window(window);
                                        });
                                    }
                                }
                                TrayAction::OpenPhrases => {
                                    let view_opt = loop_main_view.borrow().clone();
                                    if let (Some(h), Some(view)) = (*loop_main_handle.borrow(), view_opt) {
                                        let _ = h.update(cx, |_, window, cx| {
                                            platform::show_main_window(window);
                                            view.update(cx, |v, cx| v.open_phrases(window, cx));
                                        });
                                    }
                                }
                                TrayAction::OpenSettings => {
                                    let view_opt = loop_main_view.borrow().clone();
                                    if let (Some(h), Some(view)) = (*loop_main_handle.borrow(), view_opt) {
                                        let _ = h.update(cx, |_, window, cx| {
                                            platform::show_main_window(window);
                                            view.update(cx, |v, cx| v.open_settings(window, cx));
                                        });
                                    }
                                }
                                TrayAction::OpenSetup => {
                                    loop_state.update(cx, |st, cx| {
                                        st.show_setup(SetupStep::Camera);
                                        cx.notify();
                                    });
                                    if let Some(h) = *loop_main_handle.borrow() {
                                        let _ = h.update(cx, |_, window, _| {
                                            platform::show_main_window(window);
                                        });
                                    }
                                }
                                TrayAction::PreviewCamera => {
                                    loop_state.update(cx, |st, cx| {
                                        st.preview_camera();
                                        cx.notify();
                                    });
                                    if let Some(h) = *loop_main_handle.borrow() {
                                        let _ = h.update(cx, |_, window, _| {
                                            platform::show_main_window(window);
                                        });
                                    }
                                }
                                TrayAction::About => platform::show_about_panel(),
                                TrayAction::Quit => cx.quit(),
                            }
                        }

                        // 3. Advance recording and reading, and the elapsed timer.
                        let now = Instant::now();
                        let phase = loop_state.read(cx).phase.clone();
                        let due = now.duration_since(loop_services.borrow().last_tick)
                            >= Duration::from_millis(900);
                        let second = phase == Phase::Recording && due;
                        if second {
                            loop_services.borrow_mut().last_tick = now;
                        }
                        // Real backends are polled every turn; the stubs pace their drafts.
                        let setup_preview = loop_state.read(cx).setup_preview;
                        if second
                            || phase == Phase::Reading
                            || setup_preview
                            || (!stub && phase == Phase::Recording)
                        {
                            loop_state.update(cx, |st, cx| {
                                st.tick();
                                cx.notify();
                            });
                        }

                        // 4. Reveal the setup example one word at a time.
                        let view = loop_main_view.borrow().clone();
                        if let Some(view) = view {
                            let on_camera_step =
                                loop_state.read(cx).setup == Some(SetupStep::Camera);
                            let total = loop_state
                                .read(cx)
                                .language()
                                .example()
                                .split_whitespace()
                                .count();
                            let due = now.duration_since(loop_services.borrow().last_word_step)
                                >= Duration::from_millis(350);
                            let shown = view.read(cx).setup_word_count;
                            if on_camera_step && due && shown < total {
                                loop_services.borrow_mut().last_word_step = now;
                                view.update(cx, |v, cx| {
                                    v.setup_word_count += 1;
                                    cx.notify();
                                });
                            } else if !on_camera_step && shown != 1 {
                                view.update(cx, |v, _| v.setup_word_count = 1);
                            }
                        }

                        // 5. Sync tray state + HUD visibility/auto-dismiss.
                        let active = platform::is_app_active();
                        let became_active = active && !loop_services.borrow().app_active;
                        let activity_changed = active != loop_services.borrow().app_active;
                        loop_services.borrow_mut().app_active = active;
                        if became_active {
                            // Permissions may have changed in System Settings.
                            loop_state.update(cx, |st, cx| {
                                st.refresh_access();
                                cx.notify();
                            });
                        }
                        let handle = *loop_main_handle.borrow();
                        let main_visible = handle
                            .and_then(|h| {
                                h.update(cx, |_, w, _| platform::is_window_visible(w)).ok()
                            })
                            .unwrap_or(false);
                        // The setup camera step shows the feed while its window is on screen.
                        loop_state.update(cx, |st, cx| {
                            let changed = st.sync_setup_preview(main_visible);
                            let retired = st.take_retired_previews();
                            if changed || !retired.is_empty() {
                                cx.notify();
                            }
                            for image in retired {
                                cx.drop_image(image, None);
                            }
                        });
                        let hud_wanted = {
                            let s = loop_state.read(cx);
                            let phase = s.phase.clone();
                            let mut svc = loop_services.borrow_mut();
                            svc.tray.sync_state(
                                &phase,
                                s.primary_action(),
                                &s.status(),
                                s.can_configure(),
                                s.can_configure() && !s.camera_blocked() && !s.holding_for_insert(),
                            );
                            if phase != svc.last_phase || activity_changed {
                                svc.last_phase = phase.clone();
                                let settled = !active
                                    && !phase.is_active()
                                    && !matches!(phase, Phase::Waiting | Phase::Idle);
                                let secs = if phase == Phase::Inserted { 2 } else { 15 };
                                svc.hud_dismiss_at =
                                    settled.then(|| now + Duration::from_secs(secs));
                            }
                            let expired = svc.hud_dismiss_at.is_some_and(|t| now >= t);
                            s.should_show_hud(active && main_visible) && !expired
                        };

                        let hud_changed = loop_services.borrow().hud_shown != hud_wanted;
                        if hud_changed {
                            loop_services.borrow_mut().hud_shown = hud_wanted;
                            if let Some(h) = *loop_hud_handle.borrow() {
                                let _ = h.update(cx, |_, window, _| {
                                    if hud_wanted {
                                        platform::show_hud_window(
                                            window,
                                            HUD_WIDTH as f64,
                                            HUD_HEIGHT as f64,
                                        );
                                    } else {
                                        platform::hide_hud_window(window);
                                    }
                                });
                            }
                        }

                        // Refresh HUD contents while visible.
                        if hud_wanted {
                            if let Some(h) = *loop_hud_handle.borrow() {
                                let _ = h.update(cx, |_, window, _| {
                                    window.refresh();
                                });
                            }
                        }
                    });
                }
            })
            .detach();
        });
}
