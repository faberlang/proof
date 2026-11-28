//! DB0 feasibility probe for a resource-owning SQLite cursor and writer.
//!
//! This is deliberately a Rust-only probe. It does not claim that the current
//! Faber language can express these handles. The worker thread owns the
//! `Connection`, `Statement` and `Rows` values, so the statement borrow remains
//! lexical and no lifetime extension or whole-result collection is needed.

use rusqlite::{Connection, params};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread::{self, JoinHandle};
use std::time::Duration;

const BUSY_TIMEOUT: Duration = Duration::from_millis(250);

/// A row is owned before it crosses the cursor channel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OwnedRow {
    pub id: i64,
    pub payload: String,
    pub amount_milli: i64,
}

/// Lifecycle facts exposed by the probe for assertions and receipts.
#[derive(Debug)]
pub struct ResourceEvents {
    pub rows_fetched: Arc<AtomicUsize>,
    pub statement_closed: Arc<AtomicBool>,
    pub connection_closed: Arc<AtomicBool>,
}

impl Default for ResourceEvents {
    fn default() -> Self {
        Self {
            rows_fetched: Arc::new(AtomicUsize::new(0)),
            statement_closed: Arc::new(AtomicBool::new(false)),
            connection_closed: Arc::new(AtomicBool::new(false)),
        }
    }
}

impl ResourceEvents {
    #[cfg(test)]
    fn snapshot(&self) -> EventSnapshot {
        EventSnapshot {
            rows_fetched: self.rows_fetched.load(Ordering::SeqCst),
            statement_closed: self.statement_closed.load(Ordering::SeqCst),
            connection_closed: self.connection_closed.load(Ordering::SeqCst),
        }
    }
}

#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EventSnapshot {
    pub rows_fetched: usize,
    pub statement_closed: bool,
    pub connection_closed: bool,
}

#[derive(Debug)]
struct WorkerReport {
    result: Result<(), String>,
}

#[derive(Debug)]
enum Command {
    Next,
    Close,
    InjectError,
}

#[derive(Debug)]
enum Response {
    Row(OwnedRow),
    End,
    Closed,
    Error(String),
}

/// Pull-based cursor. One caller owns the handle and sends at most one command
/// at a time; the worker owns every SQLite value and returns owned rows.
pub struct Cursor {
    commands: Option<Sender<Command>>,
    responses: Receiver<Response>,
    worker: Option<JoinHandle<WorkerReport>>,
    events: Arc<ResourceEvents>,
    terminal: bool,
}

impl Cursor {
    pub fn open(path: &Path) -> Result<Self, String> {
        let (command_tx, command_rx) = channel();
        let (response_tx, response_rx) = channel();
        let path = path.to_owned();
        let events = Arc::new(ResourceEvents::default());
        let worker_events = Arc::clone(&events);
        let worker = thread::Builder::new()
            .name("db-hardening-sqlite-cursor".to_owned())
            .spawn(move || worker_main(path, command_rx, response_tx, worker_events))
            .map_err(|error| error.to_string())?;
        Ok(Self {
            commands: Some(command_tx),
            responses: response_rx,
            worker: Some(worker),
            events,
            terminal: false,
        })
    }

    pub fn events(&self) -> Arc<ResourceEvents> {
        Arc::clone(&self.events)
    }

    pub fn pull(&mut self) -> Result<Option<OwnedRow>, String> {
        if self.terminal {
            return Ok(None);
        }
        self.send(Command::Next)?;
        match self.responses.recv().map_err(|error| error.to_string())? {
            Response::Row(row) => Ok(Some(row)),
            Response::End | Response::Closed => {
                self.terminal = true;
                Ok(None)
            }
            Response::Error(error) => {
                self.terminal = true;
                Err(error)
            }
        }
    }

    /// Test-only provider failure. The worker still drops its statement and
    /// connection before the join returns.
    pub fn inject_error(&mut self) -> Result<(), String> {
        if self.terminal {
            return Err("cursor already terminal".to_owned());
        }
        self.send(Command::InjectError)?;
        self.terminal = true;
        match self.responses.recv().map_err(|error| error.to_string())? {
            Response::Error(error) => Err(error),
            response => Err(format!("expected injected error, got {response:?}")),
        }
    }

    fn send(&self, command: Command) -> Result<(), String> {
        self.commands
            .as_ref()
            .ok_or_else(|| "cursor is closed".to_owned())?
            .send(command)
            .map_err(|error| error.to_string())
    }

    fn shutdown(&mut self) -> Option<WorkerReport> {
        if !self.terminal {
            if let Some(commands) = &self.commands {
                let _ = commands.send(Command::Close);
                let _ = self.responses.recv();
            }
            self.terminal = true;
        }
        self.commands.take();
        self.worker.take().map(|worker| {
            let report = worker.join().unwrap_or_else(|_| WorkerReport {
                result: Err("cursor worker panicked".to_owned()),
            });
            let _worker_succeeded = report.result.is_ok();
            report
        })
    }
}

impl Drop for Cursor {
    fn drop(&mut self) {
        let _ = self.shutdown();
    }
}

struct CloseMark {
    closed: Arc<AtomicBool>,
}

impl Drop for CloseMark {
    fn drop(&mut self) {
        self.closed.store(true, Ordering::SeqCst);
    }
}

fn worker_main(
    path: PathBuf,
    commands: Receiver<Command>,
    responses: Sender<Response>,
    events: Arc<ResourceEvents>,
) -> WorkerReport {
    let connection = match Connection::open(path) {
        Ok(connection) => connection,
        Err(error) => {
            let text = error.to_string();
            let _ = responses.send(Response::Error(text.clone()));
            return WorkerReport { result: Err(text) };
        }
    };
    if let Err(error) = configure_connection(&connection) {
        let text = error.to_string();
        let _ = responses.send(Response::Error(text.clone()));
        return WorkerReport { result: Err(text) };
    }
    let connection_mark = CloseMark {
        closed: Arc::clone(&events.connection_closed),
    };

    let result = {
        let mut statement = match connection
            .prepare("SELECT id, payload, amount_milli FROM movement ORDER BY id")
        {
            Ok(statement) => statement,
            Err(error) => {
                let text = error.to_string();
                let _ = responses.send(Response::Error(text.clone()));
                return WorkerReport { result: Err(text) };
            }
        };
        let statement_mark = CloseMark {
            closed: Arc::clone(&events.statement_closed),
        };
        let mut rows = match statement.query([]) {
            Ok(rows) => rows,
            Err(error) => {
                let text = error.to_string();
                let _ = responses.send(Response::Error(text.clone()));
                drop(statement_mark);
                return WorkerReport { result: Err(text) };
            }
        };
        let mut outcome = Ok(());
        while let Ok(command) = commands.recv() {
            match command {
                Command::Next => match rows.next() {
                    Ok(Some(row)) => {
                        let owned = match row_to_owned(row) {
                            Ok(owned) => owned,
                            Err(error) => {
                                let text = error.to_string();
                                let _ = responses.send(Response::Error(text.clone()));
                                outcome = Err(text);
                                break;
                            }
                        };
                        events.rows_fetched.fetch_add(1, Ordering::SeqCst);
                        if responses.send(Response::Row(owned)).is_err() {
                            outcome = Err("cursor consumer dropped response channel".to_owned());
                            break;
                        }
                    }
                    Ok(None) => {
                        let _ = responses.send(Response::End);
                        break;
                    }
                    Err(error) => {
                        let text = error.to_string();
                        let _ = responses.send(Response::Error(text.clone()));
                        outcome = Err(text);
                        break;
                    }
                },
                Command::Close => {
                    let _ = responses.send(Response::Closed);
                    break;
                }
                Command::InjectError => {
                    let _ = responses.send(Response::Error(
                        "injected database cursor failure".to_owned(),
                    ));
                    outcome = Err("injected database cursor failure".to_owned());
                    break;
                }
            }
        }
        drop(rows);
        drop(statement);
        drop(statement_mark);
        outcome
    };
    drop(connection);
    drop(connection_mark);
    // The connection marker is dropped after the connection itself so tests can
    // assert both lexical scopes.
    WorkerReport { result }
}

fn row_to_owned(row: &rusqlite::Row<'_>) -> rusqlite::Result<OwnedRow> {
    Ok(OwnedRow {
        id: row.get(0)?,
        payload: row.get(1)?,
        amount_milli: row.get(2)?,
    })
}

fn configure_connection(connection: &Connection) -> rusqlite::Result<()> {
    connection.busy_timeout(BUSY_TIMEOUT)?;
    connection.pragma_update(None, "journal_mode", "WAL")?;
    connection.pragma_update(None, "synchronous", "NORMAL")?;
    Ok(())
}

/// A single writer owner. The transaction and prepared statement are lexical,
/// so an error before `commit` rolls back when the transaction drops.
pub struct Writer {
    connection: Connection,
    statements_prepared: usize,
    executions: usize,
}

impl Writer {
    pub fn open(path: &Path) -> rusqlite::Result<Self> {
        let connection = Connection::open(path)?;
        configure_connection(&connection)?;
        Ok(Self {
            connection,
            statements_prepared: 0,
            executions: 0,
        })
    }

    pub fn apply_batch(
        &mut self,
        rows: &[(String, i64)],
        fail_after: Option<usize>,
    ) -> Result<usize, String> {
        let transaction = self
            .connection
            .transaction()
            .map_err(|error| error.to_string())?;
        let mut statement = transaction
            .prepare(
                "INSERT INTO totals (key, amount_milli) VALUES (?1, ?2)\n                 ON CONFLICT(key) DO UPDATE SET amount_milli = totals.amount_milli + excluded.amount_milli",
            )
            .map_err(|error| error.to_string())?;
        let mut changed = 0;
        let mut executions = 0;
        for (index, (key, amount)) in rows.iter().enumerate() {
            if fail_after == Some(index) {
                return Err("injected writer failure before commit".to_owned());
            }
            changed += statement
                .execute(params![key, amount])
                .map_err(|error| error.to_string())?;
            executions += 1;
        }
        drop(statement);
        transaction.commit().map_err(|error| error.to_string())?;
        self.statements_prepared += 1;
        self.executions += executions;
        Ok(changed)
    }

    pub fn stats(&self) -> (usize, usize) {
        (self.statements_prepared, self.executions)
    }

    pub fn scalar_i64(&self, sql: &str) -> rusqlite::Result<i64> {
        self.connection.query_row(sql, [], |row| row.get(0))
    }
}

#[cfg(test)]
#[path = "lib_test.rs"]
mod tests;
