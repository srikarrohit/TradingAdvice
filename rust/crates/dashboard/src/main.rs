//! Port of `archive/dashboard/app.py`: Axum + Tera web app. Stub only --
//! not yet implemented. See the migration plan for route-by-route porting
//! order (17 templates in archive/dashboard/templates/, ~22 routes).

fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt::init();
    tracing::info!("dashboard: not yet implemented (Python original: archive/dashboard/app.py)");
    Ok(())
}
