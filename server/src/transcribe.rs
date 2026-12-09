use std::{path::Path, sync::Arc, time::Duration};

use anyhow::{bail, Context, Result};
use rusqlite::{params, OptionalExtension};
use serde::Deserialize;
use tokio::process::Command;

use crate::{api::App, windows::decode};

#[derive(Deserialize)]
struct Output {
    transcription: Vec<Piece>,
}

#[derive(Deserialize)]
struct Piece {
    offsets: Offsets,
    text: String,
    #[serde(default)]
    words: Vec<Word>,
}

#[derive(Deserialize)]
struct Word {
    offsets: Offsets,
    text: String,
}

#[derive(Deserialize)]
struct Offsets {
    from: i64,
    to: i64,
}

/// Transcribe 2 returns a whole window as one piece. Its words, with their own times, are
/// grouped into sentences as (start_ms, end_ms, text), so a segment is about one reply.
fn sentences(words: Vec<Word>) -> Vec<(i64, i64, String)> {
    let mut out: Vec<(i64, i64, String)> = vec![];
    let mut open = false;
    for w in words {
        let text = w.text.trim();
        if text.is_empty() {
            continue;
        }
        match out.last_mut() {
            Some(s) if open => {
                s.1 = w.offsets.to;
                s.2.push(' ');
                s.2.push_str(text);
            }
            _ => out.push((w.offsets.from, w.offsets.to, text.to_string())),
        }
        open = !text.ends_with(['.', '?', '!', '\u{2026}']);
    }
    out
}

/// Segments of `wav` as (start_ms, end_ms, text), clamped to `len_ms`.
// ponytail: one crispasr process per window; loading the model is under a second of the
// ~7 s a full window takes on 4 cores. A resident crispasr-server if that share grows.
async fn transcribe(wav: &Path, len_ms: i64) -> Result<Vec<(i64, i64, String)>> {
    let model = std::env::var("MICTAP_ASR_MODEL").context("MICTAP_ASR_MODEL not set")?;
    let json = wav.with_extension("json");
    let out = Command::new("crispasr")
        .args([
            "-t",
            "4",
            "-m",
            &model,
            "-l",
            "auto",
            "--transcript-mode",
            "clean",
            "-ojf",
            "-of",
        ])
        .arg(wav.with_extension(""))
        .arg("-f")
        .arg(wav)
        .output()
        .await
        .context("crispasr")?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        bail!("crispasr: {}", stderr.lines().last().unwrap_or_default());
    }
    let parsed: Output =
        serde_json::from_slice(&std::fs::read(&json).context("crispasr json")?).context("crispasr json")?;
    let _ = std::fs::remove_file(&json);
    Ok(parsed
        .transcription
        .into_iter()
        .flat_map(|p| match p.words.is_empty() {
            true => vec![(p.offsets.from, p.offsets.to, p.text.trim().to_string())],
            false => sentences(p.words),
        })
        .filter(|(_, _, text)| !text.is_empty())
        .map(|(from, to, text)| {
            let start = from.clamp(0, len_ms);
            (start, to.clamp(start, len_ms), text)
        })
        .collect())
}

/// Transcribes the oldest pending window. Returns false when there is none, or when it
/// failed and will be retried after a pause.
pub async fn step(app: &App) -> Result<bool> {
    let next = app
        .db
        .lock()
        .await
        .query_row(
            "SELECT w.id, w.recording, w.file, w.track, w.offset_ms, w.start_ms, w.end_ms
             FROM windows w JOIN recordings r ON r.id = w.recording
             WHERE NOT w.done AND r.status != 'failed' AND r.retry_at <= ?1 ORDER BY w.id LIMIT 1",
            [crate::db::now_ms()],
            |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?,
                    r.get::<_, i64>(4)?,
                    r.get::<_, i64>(5)?,
                    r.get::<_, i64>(6)?,
                ))
            },
        )
        .optional()?;
    let Some((wid, id, file, track, offset_ms, start_ms, end_ms)) = next else {
        return Ok(false);
    };
    let dir = app.recording_dir(&id);
    let wav = dir.join(".asr.wav");
    let res = async {
        let len_ms = decode(&dir.join(&file), start_ms, Some(end_ms - start_ms), &wav).await?;
        transcribe(&wav, len_ms).await
    }
    .await;
    let _ = std::fs::remove_file(&wav);

    let mut db = app.db.lock().await;
    let segs = match res {
        Ok(r) => r,
        Err(e) => {
            eprintln!("{id}: transcribing window {wid}: {e:#}");
            // Not final: the window stays pending and is retried after the backoff.
            return Ok(crate::db::fail(&db, &id, &format!("transcribing: {e:#}"))?);
        }
    };
    let tx = db.transaction()?;
    let base = offset_ms + start_ms;
    for (s, e, text) in segs {
        tx.execute(
            "INSERT INTO segments (recording, window, track, start_ms, end_ms, text)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![id, wid, track, base + s, base + e, text],
        )?;
    }
    tx.execute("UPDATE windows SET done = 1 WHERE id = ?1", [wid])?;
    crate::assemble::derive(&tx, &id)?;
    tx.execute("UPDATE recordings SET attempts = 0 WHERE id = ?1", [&id])?;
    tx.commit()?;
    Ok(true)
}

/// The single transcription worker: one window at a time.
pub async fn run(app: Arc<App>) {
    loop {
        match step(&app).await {
            Ok(true) => continue,
            Ok(false) => {}
            Err(e) => eprintln!("transcribe: {e:#}"),
        }
        tokio::time::sleep(Duration::from_secs(5)).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_become_sentences() {
        let w = |from, to, text: &str| Word {
            offsets: Offsets { from, to },
            text: text.into(),
        };
        let words = vec![
            w(0, 400, "Ja,"),
            w(400, 900, "prima."),
            w(1500, 1800, " Hallo? "),
            w(2000, 2100, ""),
            w(2100, 2500, "Zijn"),
        ];
        assert_eq!(
            sentences(words),
            [
                (0, 900, "Ja, prima.".into()),
                (1500, 1800, "Hallo?".into()),
                (2100, 2500, "Zijn".into())
            ]
        );
        assert_eq!(sentences(vec![]), []);
    }

    /// Needs ffmpeg, whisper-vad-speech-segments and crispasr on PATH,
    /// MICTAP_VAD_MODEL and MICTAP_ASR_MODEL.
    #[tokio::test]
    #[ignore]
    async fn transcribes_dutch() {
        let tmp = tempfile::tempdir().unwrap();
        let mut app = App::open(tmp.path().to_path_buf()).unwrap();
        app.vault = tmp.path().join("vault");
        std::fs::create_dir_all(&app.vault).unwrap();
        let dir = app.recording_dir("r1");
        std::fs::create_dir_all(&dir).unwrap();
        crate::db::ensure_recording(&*app.db.lock().await, "r1", "laptop").unwrap();
        std::fs::write(
            dir.join("meta.json"),
            r#"{"id":"r1","started_ms":0,"app":"Zen","segments":[
                {"file":"00-mic.oga","key":"mic","target":"x","offset_ms":5000,"end_ms":null}]}"#,
        )
        .unwrap();
        std::fs::copy(
            concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/dutch-8s.oga"),
            dir.join("00-mic.oga"),
        )
        .unwrap();
        crate::windows::advance(&app, "r1", true).await.unwrap();
        while step(&app).await.unwrap() {}

        let db = app.db.lock().await;
        let status: String = db.query_row("SELECT status FROM recordings", [], |r| r.get(0)).unwrap();
        assert_eq!(status, "receiving");
        let segs: Vec<(String, i64, i64, String)> = db
            .prepare("SELECT track, start_ms, end_ms, text FROM segments ORDER BY id")
            .unwrap()
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap();
        let mut prev = 5_000;
        for (track, s, e, _) in &segs {
            assert_eq!(track, "room");
            // The fixture is 8.014 s long, and the last word ends where it does.
            assert!(prev <= *s && s <= e && *e <= 13_014, "{segs:?}");
            prev = *e;
        }
        assert!(!segs.is_empty());
        let text = segs
            .iter()
            .map(|s| s.3.as_str())
            .collect::<Vec<_>>()
            .join(" ")
            .to_lowercase();
        assert!(text.contains("westerwald"), "{text}");
    }
}
