// Prevents additional console window on Windows in release
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::sync::Mutex;
use serde::{Deserialize, Serialize};
use tauri::{
    menu::{MenuBuilder, MenuItem, MenuItemBuilder},
    tray::TrayIconBuilder,
    AppHandle, Emitter, Manager, State, Wry,
};
use tauri_plugin_notification::NotificationExt;

const TRAY_ID: &str = "antimatter-tray";

struct TrayStatusState {
    status_item: Mutex<Option<MenuItem<Wry>>>,
}

#[derive(Serialize, Deserialize)]
struct BackendStatus {
    running: bool,
    port: u16,
    url: String,
}

#[tauri::command]
fn get_backend_status() -> BackendStatus {
    BackendStatus {
        running: true,
        port: 8000,
        url: "http://127.0.0.1:8000".into(),
    }
}

#[tauri::command]
fn ping_engine() -> String {
    "Project Antimatter Sovereign Desktop Shell v0.1.0 Ready".into()
}

#[tauri::command]
fn set_tray_status(
    app: AppHandle<Wry>,
    tray_state: State<TrayStatusState>,
    state: String,
    tooltip: String,
) -> Result<(), String> {
    let label = match state.as_str() {
        "running" => "[BLUE] Status: Running Job",
        "paused_gpu" => "[AMBER] Status: Paused (GPU Busy)",
        "paused_manual" => "[AMBER] Status: Paused (Manual)",
        "error" => "[RED] Status: Attention Required",
        _ => "[GREEN] Status: Idle / Ready",
    };

    if let Some(tray) = app.tray_by_id(TRAY_ID) {
        let _ = tray.set_tooltip(Some(format!("Project Antimatter — {}", tooltip)));
    }

    if let Ok(guard) = tray_state.status_item.lock() {
        if let Some(item) = guard.as_ref() {
            let _ = item.set_text(label);
        }
    }

    Ok(())
}

#[tauri::command]
fn send_desktop_notification(app: AppHandle<Wry>, title: String, body: String) -> Result<(), String> {
    app.notification()
        .builder()
        .title(title)
        .body(body)
        .show()
        .map_err(|e| e.to_string())
}

fn main() {
    tauri::Builder::default()
        .plugin(tauri_plugin_shell::init())
        .plugin(tauri_plugin_notification::init())
        .manage(TrayStatusState {
            status_item: Mutex::new(None),
        })
        .setup(|app| {
            let status_item = MenuItemBuilder::with_id("status", "[GREEN] Status: Idle / Ready")
                .enabled(false)
                .build(app)?;
            let pause_item = MenuItemBuilder::with_id("pause", "Pause Worker").build(app)?;
            let resume_item = MenuItemBuilder::with_id("resume", "Resume Worker").build(app)?;
            let open_item = MenuItemBuilder::with_id("open", "Open Dashboard").build(app)?;
            let quit_item = MenuItemBuilder::with_id("quit", "Quit Antimatter").build(app)?;

            let tray_menu = MenuBuilder::new(app)
                .item(&status_item)
                .separator()
                .item(&pause_item)
                .item(&resume_item)
                .item(&open_item)
                .separator()
                .item(&quit_item)
                .build()?;

            if let Ok(mut guard) = app.state::<TrayStatusState>().status_item.lock() {
                *guard = Some(status_item);
            }

            let mut builder = TrayIconBuilder::with_id(TRAY_ID)
                .menu(&tray_menu)
                .tooltip("Project Antimatter — Background Worker Idle");

            if let Some(icon) = app.default_window_icon().cloned() {
                builder = builder.icon(icon);
            }

            builder
                .on_menu_event(|app_handle, event| match event.id().as_ref() {
                    "pause" => {
                        let _ = app_handle.emit("worker-pause", ());
                    }
                    "resume" => {
                        let _ = app_handle.emit("worker-resume", ());
                    }
                    "open" => {
                        if let Some(win) = app_handle.get_webview_window("main") {
                            let _ = win.show();
                            let _ = win.set_focus();
                        }
                        let _ = app_handle.emit("worker-open-dashboard", ());
                    }
                    "quit" => {
                        app_handle.exit(0);
                    }
                    _ => {}
                })
                .build(app)?;

            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            get_backend_status,
            ping_engine,
            set_tray_status,
            send_desktop_notification
        ])
        .run(tauri::generate_context!())
        .expect("Error while running Antimatter Tauri application");
}
