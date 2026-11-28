//! CloneOS `htop`-Style Real-Time Terminal OS Monitor (`cloneos top`).
//!
//! Supports both interactive 60fps TTY mode (with live `[Space]` `insmod`/`rmmod` toggling,
//! `[f]` firewall switching, and panic-safe RAII terminal restoration) and headless `--snapshot`
//! rendering for CI/non-TTY inspection.

use anyhow::Result;
use cloneos_module::{EventLevel, FirewallMode, ProcFsSnapshot, ProcStatus, SharedKernelBus};
use crossterm::{
    cursor::Show,
    event::{self, Event, KeyCode, KeyEventKind},
    execute,
    terminal::{disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen},
};
use ratatui::{
    backend::CrosstermBackend,
    layout::{Constraint, Direction, Layout},
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Borders, Cell, Gauge, List, ListItem, Paragraph, Row, Table},
    Terminal,
};
use serde_json::json;
use std::io;
use std::time::Duration;

struct RawTerminalGuard;

impl RawTerminalGuard {
    fn enter() -> Result<Self> {
        enable_raw_mode()?;
        if let Err(e) = execute!(io::stdout(), EnterAlternateScreen) {
            let _ = disable_raw_mode();
            return Err(e.into());
        }
        Ok(Self)
    }
}

impl Drop for RawTerminalGuard {
    fn drop(&mut self) {
        let _ = disable_raw_mode();
        let _ = execute!(io::stdout(), LeaveAlternateScreen, Show);
    }
}

/// Renders a clean plain-text/ASCII dashboard snapshot of `/proc/cloneos` for headless terminals & logs.
pub fn render_snapshot_text(snap: &ProcFsSnapshot) -> String {
    let raw_hit = snap
        .mmu_state
        .get("kv_cache_hit_pct")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);
    let hit_pct = if raw_hit.is_finite() { raw_hit } else { 0.0 };
    let raw_sav = snap
        .mmu_state
        .get("estimated_cost_savings_pct")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);
    let savings_pct = if raw_sav.is_finite() { raw_sav } else { 0.0 };
    let ctx_tok = snap
        .mmu_state
        .get("active_context_tokens")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);

    let mut out = String::new();
    out.push_str("========================================================================================\n");
    out.push_str(&format!(
        " CloneOS v0.1 Microkernel | Firewall: {:<20} | Modules: {}/{} ACTIVE\n",
        snap.firewall_mode.as_str(),
        snap.active_modules,
        snap.total_modules
    ));
    out.push_str(&format!(
        " Virtual Memory (MMU)     | Active Context: {:>7} tok | KV-Cache Hit: {:>5.1}% (Saved {:>4.1}%)\n",
        ctx_tok, hit_pct, savings_pct
    ));
    out.push_str("========================================================================================\n\n");

    out.push_str("[PROCESS TABLE (/proc/cloneos/procs.json)]\n");
    out.push_str(&format!(
        " {:<4} {:<4} {:<16} {:<8} {:<10} {:<7} {:<9} {:<18} {}\n",
        "PID", "PPID", "ROLE", "FORK_CTX", "BRANCH", "TURNS", "TOKENS", "STATE", "LAST_ACTIVITY"
    ));
    for p in &snap.processes {
        out.push_str(&format!(
            " {:<4} {:<4} {:<16} {:<8} {:<10} {:>2}/{:<4} {:<9} {:<18?} {}\n",
            p.pid,
            p.ppid,
            p.role,
            if p.fork_context { "shared" } else { "clean" },
            p.cow_branch,
            p.turn,
            p.max_turns,
            p.tokens_used,
            p.status,
            p.last_activity
        ));
    }

    out.push_str("\n[KERNEL MODULES (`cloneos lsmod`)]\n");
    out.push_str(&format!(
        " {:<6} {:<20} {:<21} {:<6} {:<6} {}\n",
        "SLOT", "MODULE_ID", "STATE", "CALLS", "TRAPS", "FALLBACK_WHEN_DETACHED"
    ));
    for m in &snap.modules {
        out.push_str(&format!(
            " {:<6} {:<20} {:<21} {:<6} {:<6} {}\n",
            m.slot_code,
            m.id,
            m.state.label(),
            m.invocations,
            m.errors_or_traps,
            m.fallback
        ));
    }

    out.push_str("\n[KERNEL EVENT RING (`cloneos dmesg` tail)]\n");
    for ev in snap.dmesg_tail.iter().rev().take(8).rev() {
        out.push_str(&format!(
            " [{:>6}ms] [{:<6?}] {:<18} {}\n",
            ev.elapsed_ms, ev.level, ev.code, ev.message
        ));
    }
    out
}

/// Seeds realistic live demo telemetry onto `bus` when `cloneos top --demo` is invoked.
pub fn populate_demo_telemetry(bus: &SharedKernelBus) {
    let p1 = bus.spawn_proc(0, "Orchestrator", true, false, "kernel", 20);
    let p2 = bus.spawn_proc(p1, "Bio-Scout", true, false, "readonly", 1);
    bus.update_proc(p2, |p| {
        p.turn = 1;
        p.tokens_used = 14_200;
        p.status = ProcStatus::ExitedOk;
        p.last_activity = "Scanned 5 mystery files -> GRCh38 + log1p warning".into();
    });
    let p3 = bus.spawn_proc(p1, "Worker-main", true, false, "main", 20);
    bus.update_proc(p3, |p| {
        p.turn = 3;
        p.tokens_used = 42_800;
        p.cached_tokens_read = 38_900;
        p.status = ProcStatus::KilledDeadEnd;
        p.last_activity = "TRAP: SIGBIO_STAT (missing BH-FDR padj)".into();
    });
    bus.record_module_call("trap_stat", true);
    bus.emit_event(
        "ring0.trap",
        EventLevel::Trap,
        "SIGBIO_STAT",
        Some(p3),
        "Blocked unadjusted raw p-value submission on PID 3; spawning CoW clone_1",
        json!({}),
    );

    let p4 = bus.spawn_proc(p1, "Worker-clone_1", true, false, "clone_1", 20);
    bus.update_proc(p4, |p| {
        p.turn = 4;
        p.tokens_used = 51_400;
        p.cached_tokens_read = 47_600;
        p.status = ProcStatus::Running;
        p.last_activity = "Pseudobulk PyDESeq2 (padj < 0.05) verified".into();
    });
    let p5 = bus.spawn_proc(p1, "Blind-Auditor", true, false, "clone_1", 1);
    bus.update_proc(p5, |p| {
        p.turn = 1;
        p.tokens_used = 6_100;
        p.status = ProcStatus::Auditing;
        p.last_activity = "Auditing with fork_context=false (zero CoT bias)".into();
    });

    bus.set_mmu_telemetry(json!({
        "prefix_sha256": "e83c91a4f02d...immutable",
        "active_context_tokens": 51_400,
        "soft_ceiling_tokens": 110_000,
        "kv_cache_hit_pct": 92.1,
        "estimated_cost_savings_pct": 84.7,
        "swapped_files_count": 6,
        "pinned_negative_constraints": [
            "adata.X is already log1p-normalized; use layers['counts'] for PyDESeq2"
        ]
    }));
}

/// Launches the interactive 60fps `ratatui` dashboard (`q` quit, `↑`/`↓` select module, `Space` toggle, `f` switch firewall).
pub fn run_interactive_top(bus: SharedKernelBus) -> Result<()> {
    let _guard = RawTerminalGuard::enter()?;
    let backend = CrosstermBackend::new(io::stdout());
    let mut terminal = Terminal::new(backend)?;

    let mut selected_idx = 0usize;
    loop {
        let snap = bus.full_snapshot();
        let mod_count = snap.modules.len().max(1);
        if selected_idx >= mod_count {
            selected_idx = mod_count - 1;
        }

        terminal.draw(|f| {
            let chunks = Layout::default()
                .direction(Direction::Vertical)
                .constraints([
                    Constraint::Length(4),
                    Constraint::Min(12),
                    Constraint::Length(9),
                ])
                .split(f.area());

            // 1. Header + KV-Cache Gauge (NaN-safe!)
            let raw_hit = snap
                .mmu_state
                .get("kv_cache_hit_pct")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0);
            let hit_pct = if raw_hit.is_finite() { raw_hit } else { 0.0 };
            let ratio = (hit_pct / 100.0).clamp(0.0, 1.0);

            let header_cols = Layout::default()
                .direction(Direction::Horizontal)
                .constraints([Constraint::Percentage(60), Constraint::Percentage(40)])
                .split(chunks[0]);

            let title_text = vec![
                Line::from(vec![
                    Span::styled(
                        " CloneOS v0.1 ",
                        Style::default()
                            .fg(Color::Black)
                            .bg(Color::Cyan)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::raw(format!(
                        " Firewall: {} | Modules: {}/{} ACTIVE ",
                        snap.firewall_mode.as_str(),
                        snap.active_modules,
                        snap.total_modules
                    )),
                ]),
                Line::from(" Keys: [↑/↓] Select Module  [Space] insmod/rmmod  [f] Toggle Firewall  [q] Quit"),
            ];
            f.render_widget(
                Paragraph::new(title_text)
                    .block(Block::default().borders(Borders::ALL).title("Kernel Control")),
                header_cols[0],
            );

            let gauge = Gauge::default()
                .block(
                    Block::default()
                        .borders(Borders::ALL)
                        .title("L1 Prompt KV-Cache Hit Rate"),
                )
                .gauge_style(Style::default().fg(Color::Green))
                .ratio(ratio)
                .label(format!("{hit_pct:.1}% HIT"));
            f.render_widget(gauge, header_cols[1]);

            // 2. Middle Split: Left = Hot-Swappable Modules, Right = Process Table
            let mid_cols = Layout::default()
                .direction(Direction::Horizontal)
                .constraints([Constraint::Percentage(42), Constraint::Percentage(58)])
                .split(chunks[1]);

            let mod_items: Vec<ListItem> = snap
                .modules
                .iter()
                .enumerate()
                .map(|(i, m)| {
                    let badge = match m.state.label() {
                        "ACTIVE" => Span::styled(
                            " ON  ",
                            Style::default()
                                .fg(Color::Green)
                                .add_modifier(Modifier::BOLD),
                        ),
                        "BLOCKED_BY_FIREWALL" => {
                            Span::styled(" FW  ", Style::default().fg(Color::Yellow))
                        }
                        _ => Span::styled(" OFF ", Style::default().fg(Color::DarkGray)),
                    };
                    let style = if i == selected_idx {
                        Style::default()
                            .bg(Color::DarkGray)
                            .add_modifier(Modifier::BOLD)
                    } else {
                        Style::default()
                    };
                    ListItem::new(Line::from(vec![
                        badge,
                        Span::raw(format!(
                            "[{:<5}] {:<18} (traps:{})",
                            m.slot_code, m.id, m.errors_or_traps
                        )),
                    ]))
                    .style(style)
                })
                .collect();
            f.render_widget(
                List::new(mod_items).block(
                    Block::default()
                        .borders(Borders::ALL)
                        .title("Kernel Modules (lsmod — Space to toggle)"),
                ),
                mid_cols[0],
            );

            let rows: Vec<Row> = snap
                .processes
                .iter()
                .map(|p| {
                    let st_color = match p.status {
                        ProcStatus::Running | ProcStatus::ExitedOk => Color::Green,
                        ProcStatus::TrappedBioFault
                        | ProcStatus::KilledDeadEnd
                        | ProcStatus::RejectedByAudit => Color::Red,
                        ProcStatus::Auditing | ProcStatus::SleepingBg => Color::Cyan,
                    };
                    Row::new(vec![
                        Cell::from(p.pid.to_string()),
                        Cell::from(p.role.clone()),
                        Cell::from(p.cow_branch.clone()),
                        Cell::from(format!("{}/{}", p.turn, p.max_turns)),
                        Cell::from(format!("{:?}", p.status)).style(Style::default().fg(st_color)),
                        Cell::from(p.last_activity.clone()),
                    ])
                })
                .collect();
            let proc_table = Table::new(
                rows,
                [
                    Constraint::Length(4),
                    Constraint::Length(15),
                    Constraint::Length(9),
                    Constraint::Length(6),
                    Constraint::Length(16),
                    Constraint::Min(18),
                ],
            )
            .header(
                Row::new(vec!["PID", "ROLE", "BRANCH", "TURN", "STATE", "ACTIVITY"])
                    .style(Style::default().add_modifier(Modifier::BOLD)),
            )
            .block(
                Block::default()
                    .borders(Borders::ALL)
                    .title("Process Table (/proc/cloneos/procs)"),
            );
            f.render_widget(proc_table, mid_cols[1]);

            // 3. Bottom: Live dmesg & Ring 0 BioFault Event Stream
            let logs: Vec<Line> = snap
                .dmesg_tail
                .iter()
                .rev()
                .take(6)
                .rev()
                .map(|ev| {
                    let c = match ev.level {
                        EventLevel::Trap | EventLevel::Error => Color::Red,
                        EventLevel::Warn => Color::Yellow,
                        EventLevel::Notice => Color::Cyan,
                        EventLevel::Info => Color::Gray,
                    };
                    Line::from(vec![
                        Span::styled(
                            format!("[{:>5}ms] {:<16} ", ev.elapsed_ms, ev.code),
                            Style::default().fg(c),
                        ),
                        Span::raw(ev.message.clone()),
                    ])
                })
                .collect();
            f.render_widget(
                Paragraph::new(logs).block(
                    Block::default()
                        .borders(Borders::ALL)
                        .title("Ring 0 dmesg & BioFault Stream"),
                ),
                chunks[2],
            );
        })?;

        if event::poll(Duration::from_millis(120))? {
            if let Event::Key(key) = event::read()? {
                if key.kind == KeyEventKind::Press {
                    match key.code {
                        KeyCode::Char('q') | KeyCode::Esc => break,
                        KeyCode::Down | KeyCode::Char('j') => {
                            selected_idx = (selected_idx + 1) % mod_count;
                        }
                        KeyCode::Up | KeyCode::Char('k') => {
                            selected_idx = selected_idx.checked_sub(1).unwrap_or(mod_count - 1);
                        }
                        KeyCode::Char(' ') => {
                            if let Some(m) = snap.modules.get(selected_idx) {
                                if m.state.is_active() {
                                    let _ = bus.disable_module(&m.id);
                                } else {
                                    let _ = bus.enable_module(&m.id);
                                }
                            }
                        }
                        KeyCode::Char('f') => {
                            let next = match snap.firewall_mode {
                                FirewallMode::BenchmarkBiomystery => FirewallMode::OpenDiscovery,
                                FirewallMode::OpenDiscovery => FirewallMode::BenchmarkBiomystery,
                            };
                            bus.set_firewall_mode(next);
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    Ok(())
}
