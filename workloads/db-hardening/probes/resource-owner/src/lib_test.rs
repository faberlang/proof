use super::*;
use std::sync::atomic::AtomicU64;

static NEXT_DB: AtomicU64 = AtomicU64::new(0);

struct TempDb {
    path: PathBuf,
}

impl TempDb {
    fn new() -> Self {
        let id = NEXT_DB.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "faber-db-hardening-resource-{}-{}-{}.sqlite",
            std::process::id(),
            id,
            std::thread::current().name().unwrap_or("test")
        ));
        let connection = Connection::open(&path).expect("open fixture");
        configure_connection(&connection).expect("configure fixture");
        connection
            .execute_batch(
                "CREATE TABLE movement (id INTEGER PRIMARY KEY, payload TEXT NOT NULL, amount_milli INTEGER NOT NULL);\n                 CREATE TABLE totals (key TEXT PRIMARY KEY, amount_milli INTEGER NOT NULL);",
            )
            .expect("create fixture");
        Self { path }
    }

    fn seed(&self, count: i64) {
        let connection = Connection::open(&self.path).expect("open seed");
        let transaction = connection.unchecked_transaction().expect("begin seed");
        let mut statement = transaction
            .prepare("INSERT INTO movement VALUES (?1, ?2, ?3)")
            .expect("prepare seed");
        for id in 1..=count {
            statement
                .execute(params![id, format!("row-{id}"), id * 10])
                .expect("insert seed");
        }
        drop(statement);
        transaction.commit().expect("commit seed");
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDb {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
        let _ = std::fs::remove_file(self.path.with_extension("sqlite-wal"));
        let _ = std::fs::remove_file(self.path.with_extension("sqlite-shm"));
    }
}

#[test]
fn cursor_delivers_owned_rows_incrementally() {
    let db = TempDb::new();
    db.seed(3);
    let mut cursor = Cursor::open(db.path()).expect("open cursor");
    let events = cursor.events();
    let first = cursor.pull().expect("first pull").expect("first row");
    assert_eq!(first.id, 1);
    assert_eq!(events.snapshot().rows_fetched, 1);
    let second = cursor.pull().expect("second pull").expect("second row");
    assert_eq!(second.id, 2);
    assert_eq!(first.payload, "row-1");
    assert_eq!(events.snapshot().rows_fetched, 2);
    assert!(cursor.pull().expect("third pull").is_some());
    assert!(cursor.pull().expect("exhaustion pull").is_none());
    assert_eq!(events.snapshot().rows_fetched, 3);
    drop(cursor);
    let state = events.snapshot();
    assert!(
        state.statement_closed,
        "statement scope did not close: {state:?}"
    );
    // The worker's connection marker is checked by the close test below.
}

#[test]
fn early_drop_closes_statement_and_connection() {
    let db = TempDb::new();
    db.seed(4);
    let events = {
        let mut cursor = Cursor::open(db.path()).expect("open cursor");
        let events = cursor.events();
        assert_eq!(cursor.pull().expect("pull").expect("row").id, 1);
        drop(cursor);
        events
    };
    let state = events.snapshot();
    assert!(state.statement_closed, "statement did not close: {state:?}");
    assert!(
        state.connection_closed,
        "connection did not close: {state:?}"
    );
}

#[test]
fn injected_cursor_error_closes_resources() {
    let db = TempDb::new();
    db.seed(2);
    let mut cursor = Cursor::open(db.path()).expect("open cursor");
    let events = cursor.events();
    assert_eq!(
        cursor
            .inject_error()
            .expect_err("injected error must surface"),
        "injected database cursor failure"
    );
    drop(cursor);
    let state = events.snapshot();
    assert!(state.statement_closed, "statement did not close: {state:?}");
    assert!(
        state.connection_closed,
        "connection did not close: {state:?}"
    );
}

#[test]
fn prepared_writer_reuses_statement_and_rolls_back_on_error() {
    let db = TempDb::new();
    let mut writer = Writer::open(db.path()).expect("open writer");
    assert_eq!(
        writer
            .apply_batch(&[("a".to_owned(), 10), ("b".to_owned(), 20)], None)
            .expect("commit batch"),
        2
    );
    assert_eq!(writer.stats(), (1, 2));
    assert_eq!(
        writer.scalar_i64("SELECT SUM(amount_milli) FROM totals"),
        Ok(30)
    );
    let before = writer
        .scalar_i64("SELECT COUNT(*) FROM totals")
        .expect("count");
    assert!(
        writer
            .apply_batch(&[("a".to_owned(), 7), ("c".to_owned(), 9)], Some(1))
            .is_err()
    );
    assert_eq!(
        writer
            .scalar_i64("SELECT COUNT(*) FROM totals")
            .expect("count"),
        before,
        "failed batch was not rolled back"
    );
    assert_eq!(
        writer.scalar_i64("SELECT amount_milli FROM totals WHERE key = 'a'"),
        Ok(10),
        "failed batch changed an existing row"
    );
}

#[test]
fn wal_reader_and_separate_writer_progress_together() {
    let db = TempDb::new();
    db.seed(2);
    let mut cursor = Cursor::open(db.path()).expect("open reader cursor");
    assert_eq!(cursor.pull().expect("read").expect("row").id, 1);
    let mut writer = Writer::open(db.path()).expect("open writer");
    writer
        .apply_batch(&[("read-while-open".to_owned(), 42)], None)
        .expect("WAL writer while reader is open");
    assert_eq!(writer.scalar_i64("SELECT COUNT(*) FROM totals"), Ok(1));
    drop(cursor);
}
