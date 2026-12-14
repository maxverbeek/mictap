# Context

Domain terms used across the code and docs.

- **Recording**: one meeting, identified by an id; uploaded as one or more files.
- **Track**: `room` (the mic) or `remote` (the meeting app's playback). Tracks are
  transcribed and diarized separately and never clustered together.
- **Window**: a stretch of a track's audio, at most 30 s, cut on speech pauses; the unit
  Transcribe 2 transcribes.
- **Model outputs**: what the models produced for a recording, per track, before the app
  interprets it: the transcriber's **segments** (times and text), sherpa's **turns** (times
  and sherpa's own cluster id), and one CAM++ **embedding** per turn. Never modified;
  the segments expire a configurable number of days (shorter than the audio) after the
  recording is done, the turns are kept. Everything the app shows is **derived** from
  them and kept durably.
- **Rediarize**: discard a recording's turns and embeddings, run sherpa and CAM++ on its
  audio again, and derive anew. Needs the audio; the segments are kept, or
  transcribed again when they expired.
- **Segment**: one sentence of a window's transcript, timed by its first and last word.
  Can span a reply by someone else.
- **Turn**: one stretch of a track attributed to a single sherpa cluster.
- **Cluster**: a group of turns the app treats as one speaker, after folding sherpa's
  fragments and merging alike ones. Its mean embedding is kept.
- **Mixed cluster**: a cluster whose turns split into two halves that both carry real
  speech and are less alike than clusters assembly would merge: two people, or a room
  sharing one mic. Gets no suggestion, and its core teaches no voice (heard snippets
  still can).
- **Split cluster**: a cluster in which another name than its own is taught on at least 3
  lines: naming lines showed two people or more in it. Its lines are guessed only between
  those names and its own, each a centroid of the line voices it taught there and the turns
  whose lines all carry it (its own name also its core).
- **Heard snippet**: a line of a label that was listened to before confirming its name,
  kept (only that speaker) or marked wrong. Each kept one becomes a voice.
- **Label**: a cluster's name within its recording, `room/S1`, numbered by first
  appearance.
- **Line**: a segment, or part of one, attributed to one label; what the transcript shows.
- **Assembly**: derives a recording's lines and clusters (with their means) from its model
  outputs: fold fragments, merge alike clusters, split segments into lines, merge tracks,
  drop echoes. Pure; knows nothing of names.
- **Core**: the mean embedding of a cluster's turns most alike to its mean, covering 70% of
  its speech; outliers and folded fragments left out, and the turns holding a line of it
  named otherwise (or `?`).
- **Voice**: an embedding learned for a confirmed name: a cluster's core, or a snippet of
  it that was heard. A cluster can teach several; a person confirmed in five recordings
  has at least five.
- **Suggestion**: a name proposed for a cluster by matching it against every voice except the
  ones it taught itself (so other recordings, and other clusters and named lines of its own);
  recomputed on every read; only when one name clearly wins, else the cluster stays unknown. Part of
  name resolution, not of assembly. Never learned nor stored; its lines show it as a guess, in the transcript too.
- **Confirmed name**: a name typed, or a suggestion accepted. Only confirmed names teach
  voices. A label can also be answered `?` (several people,
  or unsure): confirmed, so never asked or suggested again, but no name and no voice.
- **Line name**: a name set for one line, overriding its label's; `?` when that line is
  mixed or unsure. Kept by track and time, since lines are derived anew: a line takes the
  line name whose span holds its midpoint.
- **Line voice**: a CAM++ embedding of one line's own audio, computed after diarizing (none
  for lines under 300 ms). Kept by track and time like line names, and kept durably, so lines
  are guessed anew whenever a voice is learned. Teaching a line learns its line voice, else
  the mean of the turns under it.
- **Line state**: every line is in one of three, shown alike on the page, in the API and in
  the transcript:
  - **Taught**: it taught a voice: it has a line name other than `?`, or it was a heard
    snippet when its label was confirmed. Shows that name, dark on the page.
  - **Guessed**: shows a name the server is fairly sure of, recomputed on every read: its
    label's confirmed name or suggestion, and the name its line voice clearly matches best
    among all voices (but the ones it taught itself); either one alone, or both when they
    agree. In a split cluster instead the centroid its line voice is clearly nearest to.
    Light on the page.
  - **Unknown**: neither, the two disagree (the ones to check), or a line name `?`. Shows `?`.
- **Event**: one thing done to a recording's names: a label confirmed (with the snippets
  heard, and whether its whole track was named at once), a line named or cleared, a line
  seen, a rediarize, a forget (everything named before it is dropped), guesses written. Appended to the recording's log in order and never edited: the only
  truth about names. Voices are a cache of what the log teaches, rebuilt at startup.
- **Known**: everything name resolution reads for one recording: its events, lines,
  clusters, turns and line voices, plus the voices of every recording. Exported as JSON to
  replay resolution on a real meeting.
- **Seen line**: a guessed line played on the page under the name it showed, and not renamed.
  An event, raw: what it is worth is decided at resolution, never stored as a voice. Nothing
  weighs it yet.
- **Name resolution**: folds a recording's log: teaches its voices (what a sample is, which
  snippets count, the core or clean core) and derives line states, suggestions and
  attendees from them and the other recordings' voices. Pure, like assembly; the thresholds
  and the split and mixed rules live in it and nowhere else, and a change to them applies
  to what was taught before.
- **Pin**: a guess as the transcript shows it, kept by track and time like a line name. In
  force until written again, a line is named over it, its label is answered, or a rediarize.
  A guess without a pin of the same name is **unwritten**: the page shows it in orange.
  Written (an event, with why): all of them at the first transcript (fresh), the ones a
  naming in the recording changed (followed), and all again when the user asks (accepted).
- **Transcript**: the note written to the vault; derived, never read back (but for the
  one-time adoption of older notes' names as pins). Shows what was taught, else the pin,
  else a confirmed label's name on the lines guessed as it; guesses changed by what other
  recordings taught wait until the user has them written.
