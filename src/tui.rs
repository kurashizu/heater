//! btop-style terminal dashboard: live charts of temperature and load for
//! CPU + GPU, plus a controller section with adjustable parameters.
//!
//! The TUI owns the terminal while it runs and drives the control loop
//! from a dedicated render thread. The render thread:
//!
//! 1. Calls `controller.tick()` once per frame.
//! 2. Drains input events from crossterm and applies them to `LiveParams`.
//! 3. Redraws the dashboard with ratatui.
//!
//! The control loop is paced by the actual frame interval
//! (`1 / frame_rate`). We treat `interval_ms` as the *control* interval
//! the loop aims for; the render loop runs a bit faster (default 10 Hz)
//! so the UI feels responsive even when the controller is slow.

use std::io::{stdout, Stdout};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Clear, List, ListItem, Paragraph, Wrap};
use ratatui::Terminal;

use crate::config::{LiveParams, Params, Snapshot};
use crate::controller::Controller;

const FRAME_HZ: u64 = 10;
const FRAME: Duration = Duration::from_millis(1000 / FRAME_HZ);

/// Identifiers for the adjustable fields, cycled with Tab / arrows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Field {
    CpuTemp,
    GpuTemp,
    CpuLoad,
    GpuLoad,
    Kp,
    Ki,
    Margin,
    Interval,
    DoCpu,
    DoGpu,
    Reset,
    Quit,
}

const FIELDS: &[Field] = &[
    Field::CpuTemp,
    Field::GpuTemp,
    Field::CpuLoad,
    Field::GpuLoad,
    Field::Kp,
    Field::Ki,
    Field::Margin,
    Field::Interval,
    Field::DoCpu,
    Field::DoGpu,
    Field::Reset,
    Field::Quit,
];

struct Ui {
    selected: usize,
    show_help: bool,
}

impl Ui {
    fn new() -> Self {
        Self {
            selected: 0,
            show_help: false,
        }
    }

    fn current(&self) -> Field {
        FIELDS[self.selected]
    }

    fn move_selection(&mut self, delta: i32) {
        let n = FIELDS.len() as i32;
        let mut i = self.selected as i32 + delta;
        if i < 0 {
            i += n;
        }
        if i >= n {
            i -= n;
        }
        self.selected = i as usize;
    }
}

pub fn run(
    controller: &mut Controller,
    live: Arc<LiveParams>,
    running: Arc<std::sync::atomic::AtomicBool>,
    signal_arrived: Arc<std::sync::atomic::AtomicBool>,
) -> std::io::Result<()> {
    enable_raw_mode()?;
    let mut out = stdout();
    execute!(out, EnterAlternateScreen)?;
    let backend = CrosstermBackend::new(out);
    let mut terminal = Terminal::new(backend)?;

    let result = event_loop(&mut terminal, controller, live, &running, &signal_arrived);

    // Restore terminal even on error so the user isn't stuck in alt-screen.
    disable_raw_mode().ok();
    execute!(terminal.backend_mut(), LeaveAlternateScreen).ok();
    terminal.show_cursor().ok();

    result
}

fn event_loop(
    terminal: &mut Terminal<CrosstermBackend<Stdout>>,
    controller: &mut Controller,
    live: Arc<LiveParams>,
    running: &Arc<std::sync::atomic::AtomicBool>,
    signal_arrived: &Arc<std::sync::atomic::AtomicBool>,
) -> std::io::Result<()> {
    use std::sync::atomic::Ordering;
    let mut ui = Ui::new();
    let mut last_snap: Option<Snapshot> = None;
    let mut last_tick_at = Instant::now() - FRAME; // force a tick on the first frame

    loop {
        // Honor SIGTERM / SIGINT from outside the TTY: the signal
        // handler (set up via `signal-hook` in main.rs) flips
        // `signal_arrived` to true, and the event loop bails.
        if !running.load(Ordering::SeqCst) {
            return Ok(());
        }
        if signal_arrived.swap(false, Ordering::SeqCst) {
            running.store(false, Ordering::SeqCst);
            return Ok(());
        }

        // Drive the control loop. We aim for one tick per `interval_ms`
        // but cap at the frame interval so the UI stays responsive.
        let params = live.get();
        let control_interval = Duration::from_millis(params.interval_ms.max(20) as u64);
        if last_snap.is_none() || last_tick_at.elapsed() >= control_interval {
            let snap = controller.tick();
            last_snap = Some(snap);
            last_tick_at = Instant::now();
        }

        // Render before we go to sleep on input.
        let snap = last_snap.clone().expect("snap before first tick");
        terminal.draw(|f| draw(f, &snap, &ui))?;

        // Wait for input with a short timeout. We deliberately do NOT
        // use `event::read()` here because it's blocking; instead we
        // poll with a 50 ms timeout so the loop wakes up to re-check
        // the `running` flag, refresh the chart, and notice SIGTERM
        // (which the `ctrlc` handler installs).
        let mut quit = false;
        let poll_timeout = FRAME; // ~100 ms at 10 Hz
        match event::poll(poll_timeout) {
            Ok(true) => {
                // Process *all* events that are currently buffered.
                while event::poll(Duration::from_millis(0))? {
                    match event::read() {
                        Ok(Event::Key(key)) => {
                            if key.kind != KeyEventKind::Press {
                                continue;
                            }
                            if handle_key(key, &mut ui, &live) {
                                quit = true;
                            }
                        }
                        Ok(_) => {} // ignore Resize / Focus / Mouse for now
                        Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {
                            // EINTR from a signal; loop around and re-check `running`.
                        }
                        Err(e) => return Err(e),
                    }
                }
            }
            Ok(false) => {
                // Timeout; loop around and re-check `running`.
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {
                // EINTR from a signal; loop around and re-check `running`.
            }
            Err(e) => return Err(e),
        }
        if quit {
            return Ok(());
        }
    }
}

fn handle_key(key: KeyEvent, ui: &mut Ui, live: &LiveParams) -> bool {
    // Global keys
    match key.code {
        KeyCode::Char('q') | KeyCode::Esc => return true,
        KeyCode::Char('c') if key.modifiers.contains(KeyModifiers::CONTROL) => return true,
        KeyCode::Char('?') => {
            ui.show_help = !ui.show_help;
            return false;
        }
        KeyCode::Char('r') => {
            // Reset to defaults. The default is disarmed, so `r` is
            // also the safest possible key: it stops heating and
            // restores all caps/loads to their initial values.
            let defaults = Params::default();
            live.set(&defaults);
            return false;
        }
        KeyCode::Char('a') | KeyCode::Char('A') => {
            // Master arm switch. Toggles `armed` so the controller
            // starts (or stops) drawing power. The change is visible
            // on the very next tick.
            let mut p = live.get();
            p.armed = !p.armed;
            live.set(&p);
            return false;
        }
        _ => {}
    }

    // Navigation
    let shift = key.modifiers.contains(KeyModifiers::SHIFT);
    match key.code {
        KeyCode::Tab | KeyCode::Down | KeyCode::Char('j') => {
            ui.move_selection(1);
            return false;
        }
        KeyCode::BackTab | KeyCode::Up | KeyCode::Char('k') => {
            ui.move_selection(-1);
            return false;
        }
        _ => {}
    }

    // Editing
    let mut p = live.get();
    let step = if shift { 10.0 } else { 1.0 };
    let mut changed = false;
    match (ui.current(), key.code) {
        (Field::CpuTemp, KeyCode::Right | KeyCode::Char('+') | KeyCode::Char('=')) => {
            p.cpu_temp_c = (p.cpu_temp_c + step).clamp(30.0, 110.0);
            changed = true;
        }
        (Field::CpuTemp, KeyCode::Left | KeyCode::Char('-') | KeyCode::Char('_')) => {
            p.cpu_temp_c = (p.cpu_temp_c - step).clamp(30.0, 110.0);
            changed = true;
        }
        (Field::GpuTemp, KeyCode::Right | KeyCode::Char('+') | KeyCode::Char('=')) => {
            p.gpu_temp_c = (p.gpu_temp_c + step).clamp(30.0, 120.0);
            changed = true;
        }
        (Field::GpuTemp, KeyCode::Left | KeyCode::Char('-') | KeyCode::Char('_')) => {
            p.gpu_temp_c = (p.gpu_temp_c - step).clamp(30.0, 120.0);
            changed = true;
        }
        (Field::CpuLoad, KeyCode::Right | KeyCode::Char('+') | KeyCode::Char('=')) => {
            p.cpu_target_load = (p.cpu_target_load + 0.05 * step as f32).clamp(0.0, 1.0);
            changed = true;
        }
        (Field::CpuLoad, KeyCode::Left | KeyCode::Char('-') | KeyCode::Char('_')) => {
            p.cpu_target_load = (p.cpu_target_load - 0.05 * step as f32).clamp(0.0, 1.0);
            changed = true;
        }
        (Field::GpuLoad, KeyCode::Right | KeyCode::Char('+') | KeyCode::Char('=')) => {
            p.gpu_target_load = (p.gpu_target_load + 0.05 * step as f32).clamp(0.0, 1.0);
            changed = true;
        }
        (Field::GpuLoad, KeyCode::Left | KeyCode::Char('-') | KeyCode::Char('_')) => {
            p.gpu_target_load = (p.gpu_target_load - 0.05 * step as f32).clamp(0.0, 1.0);
            changed = true;
        }
        (Field::Kp, KeyCode::Right | KeyCode::Char('+') | KeyCode::Char('=')) => {
            p.kp = (p.kp + 0.01 * step as f32).clamp(0.0, 2.0);
            changed = true;
        }
        (Field::Kp, KeyCode::Left | KeyCode::Char('-') | KeyCode::Char('_')) => {
            p.kp = (p.kp - 0.01 * step as f32).clamp(0.0, 2.0);
            changed = true;
        }
        (Field::Ki, KeyCode::Right | KeyCode::Char('+') | KeyCode::Char('=')) => {
            p.ki = (p.ki + 0.001 * step as f32).clamp(0.0, 0.5);
            changed = true;
        }
        (Field::Ki, KeyCode::Left | KeyCode::Char('-') | KeyCode::Char('_')) => {
            p.ki = (p.ki - 0.001 * step as f32).clamp(0.0, 0.5);
            changed = true;
        }
        (Field::Margin, KeyCode::Right | KeyCode::Char('+') | KeyCode::Char('=')) => {
            p.safety_margin_c = (p.safety_margin_c + 0.5 * step as f32).clamp(0.5, 30.0);
            changed = true;
        }
        (Field::Margin, KeyCode::Left | KeyCode::Char('-') | KeyCode::Char('_')) => {
            p.safety_margin_c = (p.safety_margin_c - 0.5 * step as f32).clamp(0.5, 30.0);
            changed = true;
        }
        (Field::Interval, KeyCode::Right | KeyCode::Char('+') | KeyCode::Char('=')) => {
            p.interval_ms = (p.interval_ms + (50 * step as u32)).clamp(50, 5000);
            changed = true;
        }
        (Field::Interval, KeyCode::Left | KeyCode::Char('-') | KeyCode::Char('_')) => {
            p.interval_ms = (p.interval_ms.saturating_sub(50 * step as u32)).clamp(50, 5000);
            changed = true;
        }
        (
            Field::DoCpu,
            KeyCode::Char(' ')
            | KeyCode::Right
            | KeyCode::Left
            | KeyCode::Enter
            | KeyCode::Char('+')
            | KeyCode::Char('-'),
        ) => {
            p.do_cpu = !p.do_cpu;
            changed = true;
        }
        (
            Field::DoGpu,
            KeyCode::Char(' ')
            | KeyCode::Right
            | KeyCode::Left
            | KeyCode::Enter
            | KeyCode::Char('+')
            | KeyCode::Char('-'),
        ) => {
            p.do_gpu = !p.do_gpu;
            changed = true;
        }
        (Field::Reset, KeyCode::Enter | KeyCode::Char(' ')) => {
            let defaults = Params::default();
            live.set(&defaults);
            return false;
        }
        (Field::Quit, KeyCode::Enter | KeyCode::Char(' ')) => return true,
        _ => {}
    }
    if changed {
        live.set(&p);
    }
    false
}

// --- rendering ------------------------------------------------------------

fn draw(f: &mut ratatui::Frame, snap: &Snapshot, ui: &Ui) {
    let area = f.area();
    // The ARM bar is 3 lines tall on a normal terminal, but folds to
    // a single line if the screen is too short to spare the space.
    let arm_h: u16 = if area.height >= 28 { 3 } else { 1 };
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(11),    // CPU block
            Constraint::Length(11),    // GPU block
            Constraint::Min(8),        // controller block
            Constraint::Length(arm_h), // ARM bar
            Constraint::Length(3),     // footer
        ])
        .split(area);

    draw_device_block(
        f,
        chunks[0],
        "CPU",
        snap.cpu_sensor_label.as_str(),
        snap.cpu_temp_c,
        snap.params.cpu_temp_c,
        snap.cpu_load,
        snap.params.do_cpu,
        &snap.cpu_temp_history,
        &snap.cpu_load_history,
    );
    draw_device_block(
        f,
        chunks[1],
        "GPU",
        snap.gpu_sensor_label.as_deref().unwrap_or("(none)"),
        snap.gpu_temp_c,
        snap.params.gpu_temp_c,
        snap.gpu_load,
        snap.params.do_gpu,
        &snap.gpu_temp_history,
        &snap.gpu_load_history,
    );
    draw_controller_block(f, chunks[2], snap, ui);
    draw_arm_bar(f, chunks[3], snap);
    draw_footer(f, chunks[4], snap);

    if ui.show_help {
        draw_help(f, area);
    }
}

fn draw_device_block(
    f: &mut ratatui::Frame,
    area: Rect,
    title: &str,
    sensor_label: &str,
    temp: f32,
    cap: f32,
    load: f32,
    enabled: bool,
    temp_hist: &[f32],
    load_hist: &[f32],
) {
    let block = Block::default()
        .borders(Borders::ALL)
        .title(Line::from(vec![
            Span::styled(
                format!(" {title} "),
                Style::default().add_modifier(Modifier::BOLD),
            ),
            Span::raw(if enabled { "  [ON] " } else { "  [OFF] " }),
        ]));
    let inner = block.inner(area);
    f.render_widget(block, area);

    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(2), // status line
            Constraint::Length(3), // temp chart
            Constraint::Length(3), // load chart
            Constraint::Min(0),
        ])
        .split(inner);

    // Status line
    let temp_str = if temp.is_nan() {
        "--".into()
    } else {
        format!("{temp:5.1}°C")
    };
    let load_pct = load * 100.0;
    let load_str = format!("{load_pct:5.1}%");
    let status = Paragraph::new(Line::from(vec![
        Span::styled(
            format!("{sensor_label:<10} "),
            Style::default().fg(Color::Gray),
        ),
        Span::raw("temp "),
        Span::styled(temp_str, temp_style(temp, cap)),
        Span::raw("   load "),
        Span::styled(load_str, load_style(load_pct)),
        Span::raw(format!("   cap {cap:.0}°C   cap-margin ")),
        Span::styled(
            if temp.is_nan() {
                "--".into()
            } else {
                format!("{:+.1}°C", cap - temp)
            },
            Style::default().fg(Color::DarkGray),
        ),
    ]));
    f.render_widget(status, rows[0]);

    draw_sparkline(
        f,
        rows[1],
        "temp °C",
        temp_hist,
        scale_range(temp_hist, cap - 30.0, cap + 5.0),
        " °C",
    );
    draw_sparkline(f, rows[2], "load %", load_hist, (0.0, 100.0), " %");
}

fn draw_sparkline(
    f: &mut ratatui::Frame,
    area: Rect,
    label: &str,
    data: &[f32],
    range: (f32, f32),
    suffix: &str,
) {
    if area.height < 3 {
        return;
    }
    let block = Block::default()
        .borders(Borders::ALL)
        .title(format!(" {label} "));
    let inner = block.inner(area);
    f.render_widget(block, area);

    let w = inner.width as usize;
    let h = inner.height as usize;
    let (lo, hi) = range;
    let span = (hi - lo).max(0.001);

    // Take the most recent `w` samples.
    let samples: &[f32] = if data.len() > w {
        &data[data.len() - w..]
    } else {
        data
    };

    // Build a row-major grid of `h` rows × `w` columns, where the top row
    // is the highest value. Each cell is either on (filled) or off.
    let mut lines: Vec<Line> = Vec::with_capacity(h);
    let on_style = Style::default().fg(Color::Cyan);
    let off_style = Style::default().fg(Color::DarkGray);
    for row in 0..h {
        let threshold = hi - (row as f32 + 0.5) * span / h as f32;
        let mut spans: Vec<Span<'static>> = Vec::with_capacity(w);
        for col in 0..w {
            let v = samples.get(col).copied().unwrap_or(f32::NAN);
            // NaN gaps render as spaces so the line is visually broken.
            let on = !v.is_nan() && v >= threshold;
            // Use block elements for half-height resolution when the
            // terminal is wide.
            let ch: &'static str = if on { "█" } else { " " };
            spans.push(Span::styled(ch, if on { on_style } else { off_style }));
        }
        // Right-align the latest value text into the top row.
        if row == 0 {
            let last = samples.last().copied().unwrap_or(f32::NAN);
            if !last.is_nan() {
                let txt = format!("{:>6.1}{}", last, suffix);
                let char_count = txt.chars().count();
                let start = w.saturating_sub(char_count);
                // Clear the range we're about to fill so any leftover
                // bar cells (e.g. from a multi-byte suffix) get blanked.
                for i in 0..char_count {
                    if start + i < spans.len() {
                        spans[start + i] = Span::styled(" ", Style::default());
                    }
                }
                for (i, c) in txt.chars().enumerate() {
                    if start + i < spans.len() {
                        spans[start + i] = Span::styled(
                            c.to_string(),
                            Style::default()
                                .fg(Color::White)
                                .add_modifier(Modifier::BOLD),
                        );
                    }
                }
            }
        }
        lines.push(Line::from(spans));
    }
    f.render_widget(Paragraph::new(lines), inner);
}

fn scale_range(data: &[f32], default_lo: f32, default_hi: f32) -> (f32, f32) {
    // Use the cap as the top of the range, and the min-sample minus 5°C
    // as the bottom, but never go below default_lo. We also widen the top
    // slightly above the cap so the chart shows headroom.
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    for v in data.iter().filter(|v| !v.is_nan()) {
        if *v < min {
            min = *v;
        }
        if *v > max {
            max = *v;
        }
    }
    if min.is_infinite() {
        return (default_lo, default_hi);
    }
    let lo = min.min(default_lo).min(max - 1.0);
    let hi = default_hi.max(max + 1.0);
    if hi - lo < 5.0 {
        // Avoid a degenerate range when all samples are equal.
        return (lo - 2.0, lo + 5.0);
    }
    (lo, hi)
}

fn temp_style(temp: f32, cap: f32) -> Style {
    if temp.is_nan() {
        Style::default().fg(Color::DarkGray)
    } else if temp >= cap {
        Style::default().fg(Color::Red).add_modifier(Modifier::BOLD)
    } else if temp >= cap - 5.0 {
        Style::default().fg(Color::Yellow)
    } else {
        Style::default().fg(Color::Green)
    }
}

fn load_style(load_pct: f32) -> Style {
    if load_pct >= 90.0 {
        Style::default().fg(Color::Red)
    } else if load_pct >= 50.0 {
        Style::default().fg(Color::Yellow)
    } else if load_pct > 0.0 {
        Style::default().fg(Color::Cyan)
    } else {
        Style::default().fg(Color::DarkGray)
    }
}

fn draw_controller_block(f: &mut ratatui::Frame, area: Rect, snap: &Snapshot, ui: &Ui) {
    let block = Block::default().borders(Borders::ALL).title(Span::styled(
        " controller ",
        Style::default().add_modifier(Modifier::BOLD),
    ));
    let inner = block.inner(area);
    f.render_widget(block, area);

    // Two columns: a list of adjustable fields and a status panel.
    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
        .split(inner);

    draw_field_list(f, cols[0], &snap.params, ui);
    draw_status_panel(f, cols[1], snap);
}

fn draw_field_list(f: &mut ratatui::Frame, area: Rect, p: &Params, ui: &Ui) {
    // We need the *editable* values. The snapshot only carries cap/load-target/
    // interval/enables; kp/ki/margin are stored in the controller, not the
    // snapshot. To keep things simple, we render a static set of labels and
    // show "—" for the bits we don't have. The TUI handler reads/writes the
    // full Params via `LiveParams`, so editing still works.
    let items: Vec<ListItem> = FIELDS
        .iter()
        .enumerate()
        .map(|(i, field)| {
            let selected = i == ui.selected;
            let marker = if selected { "▶ " } else { "  " };
            let label = field_label(*field);
            let value = field_value(*field, p);
            let style = if selected {
                Style::default()
                    .fg(Color::Black)
                    .bg(Color::Cyan)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default()
            };
            ListItem::new(Line::from(vec![
                Span::styled(marker, style),
                Span::styled(format!("{label:<14} "), style),
                Span::styled(value, style),
            ]))
        })
        .collect();
    let list = List::new(items);
    f.render_widget(list, area);
}

fn field_label(field: Field) -> &'static str {
    match field {
        Field::CpuTemp => "CPU cap",
        Field::GpuTemp => "GPU cap",
        Field::CpuLoad => "CPU target",
        Field::GpuLoad => "GPU target",
        Field::Kp => "kp",
        Field::Ki => "ki",
        Field::Margin => "safety margin",
        Field::Interval => "interval",
        Field::DoCpu => "CPU heating",
        Field::DoGpu => "GPU heating",
        Field::Reset => "[reset]",
        Field::Quit => "[quit]",
    }
}

fn field_value(field: Field, p: &Params) -> String {
    match field {
        Field::CpuTemp => format!("{:.0} °C", p.cpu_temp_c),
        Field::GpuTemp => format!("{:.0} °C", p.gpu_temp_c),
        Field::CpuLoad => format!("{:.0} %", p.cpu_target_load * 100.0),
        Field::GpuLoad => format!("{:.0} %", p.gpu_target_load * 100.0),
        Field::Kp => format!("{:.3}", p.kp),
        Field::Ki => format!("{:.4}", p.ki),
        Field::Margin => format!("{:.1} °C", p.safety_margin_c),
        Field::Interval => format!("{} ms", p.interval_ms),
        Field::DoCpu => {
            if p.do_cpu {
                "ON".into()
            } else {
                "OFF".into()
            }
        }
        Field::DoGpu => {
            if p.do_gpu {
                "ON".into()
            } else {
                "OFF".into()
            }
        }
        Field::Reset => "↺ defaults".into(),
        Field::Quit => "✕ quit".into(),
    }
}

fn draw_status_panel(f: &mut ratatui::Frame, area: Rect, snap: &Snapshot) {
    let st = &snap.controller_state;
    let lines = vec![
        Line::from(format!("tick  : {}", snap.tick)),
        Line::from(format!(
            "CPU PI: {:.2}   I: {:+.2}   overshoot: {}",
            st.cpu_pi, st.cpu_integral, st.cpu_overshoot_ticks
        )),
        Line::from(format!(
            "GPU PI: {:.2}   I: {:+.2}   overshoot: {}",
            st.gpu_pi, st.gpu_integral, st.gpu_overshoot_ticks
        )),
        Line::from(""),
        Line::from(Span::styled(
            "↑/↓ select  ←/→ adjust  shift = ×10",
            Style::default().fg(Color::DarkGray),
        )),
        Line::from(Span::styled(
            "space toggle  r reset  ? help  q quit",
            Style::default().fg(Color::DarkGray),
        )),
    ];
    let p = Paragraph::new(lines).wrap(Wrap { trim: false });
    f.render_widget(p, area);
}

fn draw_arm_bar(f: &mut ratatui::Frame, area: Rect, snap: &Snapshot) {
    // Big, color-coded master switch. When disarmed (the default) the
    // whole bar is dark/red, the CPU and GPU load charts visibly
    // sit at 0, and nothing draws power. Pressing `a` flips the bar
    // to bright green and the controller starts throttling to the
    // caps. The bar is the one place the user can always see the
    // armed state at a glance, even before the controller has run
    // its first tick.
    let armed = snap.params.armed;
    let (state_text, state_style) = if armed {
        (
            " ARMED — heating active ",
            Style::default()
                .bg(Color::Green)
                .fg(Color::Black)
                .add_modifier(Modifier::BOLD),
        )
    } else {
        (
            " DISARMED — press a to start heating ",
            Style::default()
                .bg(Color::Red)
                .fg(Color::White)
                .add_modifier(Modifier::BOLD),
        )
    };

    let block = Block::default()
        .borders(Borders::ALL)
        .title(Line::from(vec![
            Span::styled(" arm ", Style::default().add_modifier(Modifier::BOLD)),
            Span::raw(" "),
            Span::styled("press [a] to toggle", Style::default().fg(Color::DarkGray)),
        ]));

    if area.height >= 3 {
        // Full-size bar: state pill on the left, summary on the right.
        let cpu_state = if snap.params.do_cpu { "ON" } else { "off" };
        let gpu_state = if snap.params.do_gpu { "ON" } else { "off" };
        let inner = block.inner(area);
        f.render_widget(block, area);
        let row = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Length(38), Constraint::Min(20)])
            .split(inner);
        f.render_widget(
            Paragraph::new(Line::from(Span::styled(state_text, state_style))),
            row[0],
        );
        f.render_widget(
            Paragraph::new(Line::from(vec![
                Span::styled("  cpu ", Style::default().fg(Color::DarkGray)),
                Span::styled(
                    cpu_state,
                    Style::default().fg(if snap.params.do_cpu {
                        Color::Green
                    } else {
                        Color::DarkGray
                    }),
                ),
                Span::styled("  gpu ", Style::default().fg(Color::DarkGray)),
                Span::styled(
                    gpu_state,
                    Style::default().fg(if snap.params.do_gpu {
                        Color::Green
                    } else {
                        Color::DarkGray
                    }),
                ),
            ])),
            row[1],
        );
    } else {
        // Folded: just the state pill.
        f.render_widget(
            Paragraph::new(Line::from(Span::styled(state_text, state_style))).block(block),
            area,
        );
    }
}

fn draw_footer(f: &mut ratatui::Frame, area: Rect, snap: &Snapshot) {
    let range = snap
        .gpu_power_cap_range
        .map(|(lo, hi)| format!("power-cap {}-{} W", lo / 1000, hi / 1000))
        .unwrap_or_else(|| "power-cap n/a".to_string());
    let line = Line::from(vec![
        Span::styled(
            " he ",
            Style::default()
                .bg(Color::Cyan)
                .fg(Color::Black)
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw(" "),
        Span::styled(range, Style::default().fg(Color::DarkGray)),
    ]);
    let p = Paragraph::new(line).block(Block::default().borders(Borders::ALL).title(" status "));
    f.render_widget(p, area);
}

fn draw_help(f: &mut ratatui::Frame, area: Rect) {
    let popup = centered_rect(70, 60, area);
    f.render_widget(Clear, popup);
    let block = Block::default().borders(Borders::ALL).title(Span::styled(
        " keys ",
        Style::default().add_modifier(Modifier::BOLD),
    ));
    let text = vec![
        Line::from("a                arm / disarm heating"),
        Line::from("Tab / ↑↓         select field"),
        Line::from("← / →            adjust value"),
        Line::from("Shift + ←/→      adjust by 10×"),
        Line::from("Space            toggle CPU/GPU heating"),
        Line::from("r                reset to defaults (disarms)"),
        Line::from("?                toggle this help"),
        Line::from("q / Esc / Ctrl-C quit"),
        Line::from(""),
        Line::from(Span::styled(
            "The heater starts DISARMED. The big red bar at the bottom is the",
            Style::default().fg(Color::DarkGray),
        )),
        Line::from(Span::styled(
            "arm switch; press a to flip it green and start drawing power.",
            Style::default().fg(Color::DarkGray),
        )),
        Line::from(Span::styled(
            "Charts show the last ~12 s. The CPU/GPU panels turn red when the",
            Style::default().fg(Color::DarkGray),
        )),
        Line::from(Span::styled(
            "hotspot is at or above the cap. The hard trip forces load=0 when",
            Style::default().fg(Color::DarkGray),
        )),
        Line::from(Span::styled(
            "the cap is exceeded by 8 °C for >4 ticks.",
            Style::default().fg(Color::DarkGray),
        )),
    ];
    let p = Paragraph::new(text).block(block).wrap(Wrap { trim: false });
    f.render_widget(p, popup);
}

fn centered_rect(percent_x: u16, percent_y: u16, r: Rect) -> Rect {
    let popup_layout = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Percentage((100 - percent_y) / 2),
            Constraint::Percentage(percent_y),
            Constraint::Percentage((100 - percent_y) / 2),
        ])
        .split(r);
    Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Percentage((100 - percent_x) / 2),
            Constraint::Percentage(percent_x),
            Constraint::Percentage((100 - percent_x) / 2),
        ])
        .split(popup_layout[1])[1]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ControllerState;
    use ratatui::backend::TestBackend;

    fn dummy_snapshot() -> Snapshot {
        let mut cpu_temp_history = vec![f32::NAN; 120];
        let mut gpu_temp_history = vec![f32::NAN; 120];
        let mut cpu_load_history = vec![0.0; 120];
        let mut gpu_load_history = vec![0.0; 120];
        // Synthesize histories that look like a thermal loop: warmup,
        // overshoot the cap, controller kicks in, then settle.
        for (i, v) in cpu_temp_history.iter_mut().enumerate() {
            let x = i as f32 / 120.0;
            *v = 45.0 + 35.0 * (1.0 - (-3.0 * x).exp()) - 6.0 * ((x * 5.0).sin());
        }
        for (i, v) in gpu_temp_history.iter_mut().enumerate() {
            let x = i as f32 / 120.0;
            *v = 50.0 + 32.0 * (1.0 - (-2.5 * x).exp()) + 3.0 * ((x * 7.0).sin());
        }
        for (i, v) in cpu_load_history.iter_mut().enumerate() {
            let x = i as f32 / 120.0;
            *v = (100.0 * (1.0 - (-4.0 * x).exp()) - 20.0 * (x * 4.0).sin()).clamp(0.0, 100.0);
        }
        for (i, v) in gpu_load_history.iter_mut().enumerate() {
            let x = i as f32 / 120.0;
            *v = (90.0 * (1.0 - (-3.0 * x).exp()) + 15.0 * (x * 5.0).sin()).clamp(0.0, 100.0);
        }
        Snapshot {
            cpu_temp_c: 66.0,
            gpu_temp_c: 80.0,
            cpu_load: 0.6,
            gpu_load: 0.18,
            params: Params::default(),
            tick: 42,
            cpu_sensor_label: "Tctl".to_string(),
            gpu_sensor_label: Some("junction".to_string()),
            gpu_power_cap_range: Some((127_000, 182_000)),
            cpu_temp_history,
            gpu_temp_history,
            cpu_load_history,
            gpu_load_history,
            controller_state: ControllerState {
                cpu_integral: 0.32,
                gpu_integral: 0.08,
                cpu_pi: 0.64,
                gpu_pi: 0.18,
                cpu_overshoot_ticks: 0,
                gpu_overshoot_ticks: 0,
            },
        }
    }

    #[test]
    fn renders_into_test_backend() {
        let backend = TestBackend::new(120, 32);
        let mut terminal = Terminal::new(backend).unwrap();
        let snap = dummy_snapshot();
        let mut ui = Ui::new();
        ui.selected = 3; // GPU load field
        terminal.draw(|f| draw(f, &snap, &ui)).unwrap();
        let buf = terminal.backend().buffer().clone();
        let mut s = String::new();
        for y in 0..buf.area.height {
            for x in 0..buf.area.width {
                s.push_str(buf[(x, y)].symbol());
            }
            s.push('\n');
        }
        // Sanity: the title is rendered.
        assert!(s.contains("CPU"), "missing CPU title:\n{s}");
        assert!(s.contains("GPU"), "missing GPU title:\n{s}");
        assert!(s.contains("controller"), "missing controller block:\n{s}");
        assert!(s.contains("Tctl"), "missing sensor label:\n{s}");
        assert!(s.contains("junction"), "missing GPU sensor label:\n{s}");
        assert!(s.contains("power-cap"), "missing power-cap footer:\n{s}");
    }

    #[test]
    fn help_overlay_does_not_panic() {
        let backend = TestBackend::new(120, 32);
        let mut terminal = Terminal::new(backend).unwrap();
        let snap = dummy_snapshot();
        let mut ui = Ui::new();
        ui.show_help = true;
        terminal.draw(|f| draw(f, &snap, &ui)).unwrap();
    }

    #[test]
    fn key_handlers_apply() {
        let live = LiveParams::from_params(&Params::default());
        let mut ui = Ui::new();
        // Move to GPU cap field
        ui.selected = 1;
        let key = KeyEvent::new(KeyCode::Right, KeyModifiers::NONE);
        handle_key(key, &mut ui, &live);
        let p = live.get();
        // Right on GpuTemp (idx=1) bumps gpu_temp_c by 1°C from 90.
        assert!((p.gpu_temp_c - 91.0).abs() < 1e-3, "got {}", p.gpu_temp_c);

        // Shift+right bumps by 10
        ui.selected = 0;
        let key = KeyEvent::new(KeyCode::Right, KeyModifiers::SHIFT);
        handle_key(key, &mut ui, &live);
        let p = live.get();
        assert!((p.cpu_temp_c - 90.0).abs() < 1e-3, "got {}", p.cpu_temp_c);

        // Space on DoCpu toggles
        ui.selected = 8;
        let before = live.get().do_cpu;
        handle_key(
            KeyEvent::new(KeyCode::Char(' '), KeyModifiers::NONE),
            &mut ui,
            &live,
        );
        assert_eq!(live.get().do_cpu, !before);
    }

    #[test]
    fn dump_screen_for_visual_review() {
        // Run with: cargo test --release dump_screen -- --nocapture
        let backend = TestBackend::new(120, 32);
        let mut terminal = Terminal::new(backend).unwrap();
        let snap = dummy_snapshot();
        let mut ui = Ui::new();
        ui.selected = 3;
        terminal.draw(|f| draw(f, &snap, &ui)).unwrap();
        let buf = terminal.backend().buffer().clone();
        let mut s = String::new();
        for y in 0..buf.area.height {
            for x in 0..buf.area.width {
                s.push_str(buf[(x, y)].symbol());
            }
            s.push('\n');
        }
        println!("\n{s}");
    }

    #[test]
    fn dump_screen_with_help() {
        // Run with: cargo test --release dump_screen_with_help -- --nocapture
        let backend = TestBackend::new(120, 32);
        let mut terminal = Terminal::new(backend).unwrap();
        let snap = dummy_snapshot();
        let mut ui = Ui::new();
        ui.show_help = true;
        terminal.draw(|f| draw(f, &snap, &ui)).unwrap();
        let buf = terminal.backend().buffer().clone();
        let mut s = String::new();
        for y in 0..buf.area.height {
            for x in 0..buf.area.width {
                s.push_str(buf[(x, y)].symbol());
            }
            s.push('\n');
        }
        println!("\n{s}");
    }

    #[test]
    fn quit_keys() {
        let live = LiveParams::from_params(&Params::default());
        let mut ui = Ui::new();
        assert!(handle_key(
            KeyEvent::new(KeyCode::Char('q'), KeyModifiers::NONE),
            &mut ui,
            &live
        ));
        assert!(handle_key(
            KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE),
            &mut ui,
            &live
        ));
        assert!(handle_key(
            KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL),
            &mut ui,
            &live
        ));
    }
}
