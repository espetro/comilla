//! `Recognizer` over `crates/decode`. The model lives on a worker thread.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel};

use comilla_capture::MouthFrame;
use comilla_decode::session::{Decoder, SIDE};

use super::segment::Segmenter;
use crate::backends::{
    MouthFrameMeta, ReadFailure, Reading, RecognitionStep, Recognizer, Transcript,
};
use crate::models::{DecodeMode, OnnxModels};
use crate::store::{Language, PhraseList, normalize_phrase};

/// What the worker needs from a loaded model. `read` returns raw model text.
pub trait Engine {
    fn draft(&mut self, frames: &[MouthFrame]) -> Result<String, String>;
    fn read(&mut self, frames: &[MouthFrame]) -> Result<String, String>;
    fn match_phrase(
        &mut self,
        frames: &[MouthFrame],
        phrases: &[String],
    ) -> Result<Option<usize>, String>;
    fn set_bonus(&mut self, _bonus: Vec<i32>) {}
}

struct Onnx {
    decoder: Decoder,
    mode: DecodeMode,
}

impl Onnx {
    fn load(models: &OnnxModels) -> anyhow::Result<Self> {
        let mut decoder = Decoder::load(&models.encoder(), &models.tokens())?;
        if models.mode == DecodeMode::Hybrid {
            decoder.attach_decoder(&models.decoder_step())?;
        }
        Ok(Self {
            decoder,
            mode: models.mode,
        })
    }

    fn encode(&mut self, frames: &[MouthFrame]) -> Result<comilla_decode::session::Encode, String> {
        // The normalisation `Engine/Model.cpp` applies before the model.
        let video: Vec<f32> = frames
            .iter()
            .flat_map(|f| f.gray.iter())
            .map(|&px| (f32::from(px) / 255.0 - 0.421) / 0.165)
            .collect();
        debug_assert_eq!(video.len(), frames.len() * SIDE * SIDE);
        self.decoder
            .encode(&video, frames.len())
            .map_err(|err| format!("{err:#}"))
    }
}

impl Engine for Onnx {
    fn draft(&mut self, frames: &[MouthFrame]) -> Result<String, String> {
        let encoded = self.encode(frames)?;
        Ok(self.decoder.greedy_text(&encoded.log_probs, frames.len()))
    }

    fn read(&mut self, frames: &[MouthFrame]) -> Result<String, String> {
        let encoded = self.encode(frames)?;
        let (log_probs, n) = (&encoded.log_probs, frames.len());
        match self.mode {
            DecodeMode::Greedy => Ok(self.decoder.greedy_text(log_probs, n)),
            DecodeMode::Beam => Ok(self.decoder.beam_text(log_probs, n, 0)),
            DecodeMode::Hybrid => {
                let memory = encoded
                    .memory
                    .as_ref()
                    .ok_or("The encoder graph has no memory output")?;
                self.decoder
                    .hybrid_text(log_probs, n, 0, memory)
                    .map_err(|err| format!("{err:#}"))
            }
        }
    }

    fn match_phrase(
        &mut self,
        frames: &[MouthFrame],
        phrases: &[String],
    ) -> Result<Option<usize>, String> {
        let ids = phrases
            .iter()
            .map(|line| phrase_ids(&self.decoder.tokens, line))
            .collect::<Option<Vec<_>>>()
            .ok_or("A saved phrase cannot be spelled by the model")?;
        let encoded = self.encode(frames)?;
        let index = self
            .decoder
            .match_phrase(&encoded.log_probs, frames.len(), &ids);
        Ok(usize::try_from(index).ok())
    }

    fn set_bonus(&mut self, bonus: Vec<i32>) {
        self.decoder.set_bonus(bonus);
    }
}

/// Greedy longest-match split into English subwords, as `Phrases.header` does.
fn phrase_ids(tokens: &[String], line: &str) -> Option<Vec<i32>> {
    let words = normalize_phrase(Language::English, line)?;
    let text = format!("▁{}", words.to_uppercase().replace(' ', "▁"));
    let mut rest = text.as_str();
    let mut ids = Vec::new();
    while !rest.is_empty() {
        let (id, token) = tokens
            .iter()
            .enumerate()
            .filter(|(_, token)| !token.is_empty() && rest.starts_with(token.as_str()))
            .max_by_key(|(_, token)| token.len())?;
        ids.push(i32::try_from(id).ok()?);
        rest = &rest[token.len()..];
    }
    Some(ids)
}

/// `Language.format` for English: lower case, "I", and a capital at the start of a dictation.
fn format(raw: &str, capitalize: bool) -> String {
    let words: Vec<String> = raw
        .split_whitespace()
        .map(|word| {
            let word = word.to_lowercase();
            if word == "i" || word.starts_with("i'") {
                word.replacen('i', "I", 1)
            } else {
                word
            }
        })
        .collect();
    let mut text = words.join(" ");
    if capitalize {
        if let Some(first) = text.chars().next() {
            text.replace_range(..first.len_utf8(), &first.to_uppercase().to_string());
        }
    }
    text
}

type Load = dyn Fn() -> Result<Box<dyn Engine>, String> + Send + Sync;
type Check = dyn Fn() -> Result<(), String>;

enum Request {
    Load,
    Start {
        id: u64,
        phrases: Option<Vec<String>>,
        bonus: Vec<i32>,
    },
    Frames {
        frames: Vec<MouthFrame>,
        face_visible: bool,
    },
    Finish,
}

enum Reply {
    Reading(u64, Reading),
    Final(u64, Result<(), ReadFailure>),
}

struct Utterances {
    id: u64,
    segmenter: Segmenter,
    phrases: Option<Vec<String>>,
    /// A word has gone out, so the next utterance continues the sentence.
    spoken: bool,
    bonus: Vec<i32>,
    /// A window reached the decoder, like Swift's `session != nil`.
    motion: bool,
    error: Option<ReadFailure>,
}

fn work(load: &Load, requests: &Receiver<Request>, replies: &Sender<Reply>, live: &AtomicU64) {
    let mut engine: Option<Box<dyn Engine>> = None;
    let mut current: Option<Utterances> = None;
    while let Ok(first) = requests.recv() {
        // Take everything queued, so a slow read is followed by the freshest frames.
        let mut queue = vec![first];
        queue.extend(requests.try_iter());
        let mut finishing = false;
        for request in queue {
            match request {
                Request::Load => {
                    if engine.is_none() {
                        engine = load().map_err(|err| eprintln!("model: {err}")).ok();
                    }
                }
                Request::Start { id, phrases, bonus } => {
                    finishing = false;
                    if let Some(engine) = &mut engine {
                        engine.set_bonus(bonus.clone());
                    }
                    current = Some(Utterances {
                        id,
                        segmenter: Segmenter::new(phrases.is_some()),
                        phrases,
                        spoken: false,
                        bonus,
                        motion: false,
                        error: None,
                    });
                }
                Request::Frames {
                    frames,
                    face_visible,
                } => {
                    if let Some(current) = &mut current {
                        frames.into_iter().for_each(|f| current.segmenter.append(f));
                        if !face_visible {
                            current.segmenter.end_utterance();
                        }
                    }
                }
                Request::Finish => finishing = true,
            }
        }
        let Some(utterances) = &mut current else {
            continue;
        };
        if utterances.id != live.load(Ordering::Acquire) {
            current = None;
            continue;
        }
        if finishing {
            utterances.segmenter.end_utterance();
        }
        while let Some(window) = utterances.segmenter.next_window() {
            if utterances.id != live.load(Ordering::Acquire) || utterances.error.is_some() {
                break;
            }
            // `Recognizer.run` throws `tooLong` before opening a read.
            if window.frames.len() > 250 {
                utterances.error = Some(ReadFailure::TooLong);
                break;
            }
            utterances.motion = true;
            // A final read replaces a draft, so skip drafts once the user has stopped.
            if finishing && !window.is_final {
                continue;
            }
            if engine.is_none() {
                match load() {
                    Ok(mut loaded) => {
                        loaded.set_bonus(utterances.bonus.clone());
                        engine = Some(loaded);
                    }
                    Err(err) => {
                        utterances.error = Some(ReadFailure::Engine(err));
                        break;
                    }
                }
            }
            let Some(engine) = &mut engine else { break };
            let capitalize = !utterances.spoken;
            let result = match &utterances.phrases {
                Some(phrases) => engine.match_phrase(&window.frames, phrases).map(|found| {
                    found
                        .and_then(|i| phrases.get(i).cloned())
                        .unwrap_or_default()
                }),
                None if window.is_final => engine
                    .read(&window.frames)
                    .map(|raw| format(&raw, capitalize)),
                None => engine
                    .draft(&window.frames)
                    .map(|raw| format(&raw, capitalize)),
            };
            match result {
                Ok(text) => {
                    utterances.spoken |= window.is_final && !text.is_empty();
                    // An empty final reading still ends the utterance.
                    let reading = Reading {
                        text,
                        is_final: window.is_final,
                    };
                    let _ = replies.send(Reply::Reading(utterances.id, reading));
                }
                Err(err) => utterances.error = Some(ReadFailure::Engine(err)),
            }
        }
        if finishing {
            // `Recognizer.run` ends with `noMotion` when no read ever ran.
            let result = match utterances.error.take() {
                Some(failure) => Err(failure),
                None if !utterances.motion => Err(ReadFailure::NoMotion),
                None => Ok(()),
            };
            let _ = replies.send(Reply::Final(utterances.id, result));
            current = None;
        }
    }
}

pub struct ThreadedRecognizer {
    check: Box<Check>,
    requests: Sender<Request>,
    replies: Receiver<Reply>,
    /// The stream whose replies count; the worker drops work for any other.
    live: Arc<AtomicU64>,
    next_id: u64,
    /// Replies already read from the channel and not yet asked for.
    readings: Vec<Reading>,
    done: Option<Result<(), ReadFailure>>,
    stopped: bool,
    failed: Option<String>,
    bonus: Vec<i32>,
}

impl ThreadedRecognizer {
    pub fn new(check: Box<Check>, load: Arc<Load>) -> Self {
        let (requests, worker_requests) = channel();
        let (worker_replies, replies) = channel();
        let live = Arc::new(AtomicU64::new(0));
        let worker_live = live.clone();
        let failed = std::thread::Builder::new()
            .name("comilla-model".into())
            .spawn(move || work(&*load, &worker_requests, &worker_replies, &worker_live))
            .err()
            .map(|err| format!("Could not start the model: {err}"));
        Self {
            check,
            requests,
            replies,
            live,
            next_id: 0,
            readings: Vec::new(),
            done: None,
            stopped: false,
            failed,
            bonus: Vec::new(),
        }
    }

    fn id(&self) -> u64 {
        self.live.load(Ordering::Acquire)
    }

    /// Sorts what the worker has sent for the current stream.
    fn receive(&mut self) {
        let id = self.id();
        loop {
            match self.replies.try_recv() {
                Ok(Reply::Reading(of, reading)) if of == id => self.readings.push(reading),
                Ok(Reply::Final(of, result)) if of == id => self.done = Some(result),
                Ok(_) => {}
                Err(TryRecvError::Empty) => return,
                Err(TryRecvError::Disconnected) => {
                    self.stopped = true;
                    return;
                }
            }
        }
    }

    fn discard(&mut self) {
        self.readings.clear();
        self.done = None;
    }
}

pub fn onnx(models: OnnxModels) -> ThreadedRecognizer {
    let check = models.clone();
    ThreadedRecognizer::new(
        Box::new(move || check.check()),
        Arc::new(move || {
            Onnx::load(&models)
                .map(|engine| Box::new(engine) as Box<dyn Engine>)
                .map_err(|err| format!("{err:#}"))
        }),
    )
}

impl Recognizer for ThreadedRecognizer {
    /// Loads the model in the background so the first dictation does not wait for it.
    fn prepare(&mut self, language: Language, _: &PhraseList) -> Result<(), String> {
        if language != Language::English {
            return Err("Only English has an ONNX model".into());
        }
        (self.check)()?;
        let _ = self.requests.send(Request::Load);
        Ok(())
    }

    fn start_stream(&mut self, language: Language, phrases: &PhraseList) -> Result<(), String> {
        if let Some(err) = &self.failed {
            return Err(err.clone());
        }
        if language != Language::English {
            return Err("Only English has an ONNX model".into());
        }
        (self.check)()?;
        self.next_id += 1;
        self.live.store(self.next_id, Ordering::Release);
        self.discard();
        let _ = self.requests.send(Request::Start {
            id: self.next_id,
            phrases: phrases.enabled.then(|| phrases.lines.clone()),
            bonus: self.bonus.clone(),
        });
        Ok(())
    }

    fn set_decode_bonus(&mut self, bonus: Vec<i32>) {
        self.bonus = bonus;
    }

    fn feed_frame(&mut self, frame: &MouthFrameMeta) -> Option<RecognitionStep> {
        let _ = self.requests.send(Request::Frames {
            frames: frame.frames.clone(),
            face_visible: frame.face_visible,
        });
        None
    }

    fn take_readings(&mut self) -> Vec<Reading> {
        self.receive();
        std::mem::take(&mut self.readings)
    }

    fn finish(&mut self) -> Transcript {
        if self.requests.send(Request::Finish).is_err() {
            return Transcript::Ready(Err(ReadFailure::Engine("The model stopped".into())));
        }
        Transcript::Pending
    }

    fn poll_transcript(&mut self) -> Transcript {
        self.receive();
        match self.done.take() {
            // Every word went out through `take_readings`.
            Some(result) => Transcript::Ready(result.map(|()| String::new())),
            None if self.stopped => {
                Transcript::Ready(Err(ReadFailure::Engine("The model stopped".into())))
            }
            None => Transcript::Pending,
        }
    }

    fn cancel(&mut self) {
        self.next_id += 1;
        self.live.store(self.next_id, Ordering::Release);
        self.discard();
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::real::segment::tests::frames;

    struct Fake;

    impl Engine for Fake {
        fn draft(&mut self, _: &[MouthFrame]) -> Result<String, String> {
            Ok("I THINK".into())
        }

        fn read(&mut self, _: &[MouthFrame]) -> Result<String, String> {
            Ok("I THINK SO".into())
        }

        fn match_phrase(
            &mut self,
            _: &[MouthFrame],
            phrases: &[String],
        ) -> Result<Option<usize>, String> {
            Ok(Some(phrases.len() - 1))
        }
    }

    fn recognizer(load: Arc<Load>) -> ThreadedRecognizer {
        ThreadedRecognizer::new(Box::new(|| Ok(())), load)
    }

    fn fake() -> ThreadedRecognizer {
        recognizer(Arc::new(|| Ok(Box::new(Fake) as Box<dyn Engine>)))
    }

    fn speak(recognizer: &mut ThreadedRecognizer, phrases: &PhraseList, moving: bool) {
        recognizer.start_stream(Language::English, phrases).unwrap();
        recognizer.feed_frame(&MouthFrameMeta {
            face_visible: true,
            frames: frames(0, 40, moving),
            ..MouthFrameMeta::default()
        });
    }

    fn finals(readings: Vec<Reading>) -> Vec<String> {
        readings
            .into_iter()
            .filter(|r| r.is_final && !r.text.is_empty())
            .map(|r| r.text)
            .collect()
    }

    fn wait(recognizer: &mut ThreadedRecognizer) -> Result<String, String> {
        assert_eq!(recognizer.finish(), Transcript::Pending);
        for _ in 0..400 {
            if let Transcript::Ready(result) = recognizer.poll_transcript() {
                let words = finals(recognizer.take_readings()).join(" ");
                return result
                    .map(|rest| words + &rest)
                    .map_err(|failure| failure.message(false));
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        panic!("no transcript");
    }

    #[test]
    fn a_dictation_ends_with_formatted_text() {
        let mut recognizer = fake();
        speak(&mut recognizer, &PhraseList::default(), true);
        assert_eq!(wait(&mut recognizer), Ok("I think so".into()));
    }

    #[test]
    fn each_utterance_is_handed_out_before_the_stop() {
        let mut recognizer = fake();
        recognizer
            .start_stream(Language::English, &PhraseList::default())
            .unwrap();
        let mut utterances = Vec::new();
        for start in [0, 100] {
            // Speech, then a face that left the picture: the utterance is over.
            recognizer.feed_frame(&MouthFrameMeta {
                face_visible: false,
                frames: frames(start, 40, true),
                ..MouthFrameMeta::default()
            });
            for _ in 0..400 {
                let new = finals(recognizer.take_readings());
                if !new.is_empty() {
                    utterances.extend(new);
                    break;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
        }
        assert_eq!(utterances, ["I think so", "I think so"]);
        assert_eq!(wait(&mut recognizer), Ok(String::new()));
    }

    #[test]
    fn an_utterance_in_progress_is_read_from_its_start() {
        let mut recognizer = fake();
        speak(&mut recognizer, &PhraseList::default(), true);
        let mut readings = Vec::new();
        for _ in 0..400 {
            readings = recognizer.take_readings();
            if !readings.is_empty() {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        let partial = Reading {
            text: "I think".into(),
            is_final: false,
        };
        assert_eq!(readings, [partial]);
    }

    #[test]
    fn still_lips_are_no_motion() {
        let mut recognizer = fake();
        speak(&mut recognizer, &PhraseList::default(), false);
        assert_eq!(wait(&mut recognizer), Err("Face not visible".into()));
    }

    #[test]
    fn an_overlong_phrase_window_is_too_long() {
        let mut recognizer = fake();
        let phrases = PhraseList::from_text("Hi there.", true);
        recognizer
            .start_stream(Language::English, &phrases)
            .unwrap();
        recognizer.feed_frame(&MouthFrameMeta {
            face_visible: true,
            frames: frames(0, 300, true),
            ..MouthFrameMeta::default()
        });
        assert_eq!(wait(&mut recognizer), Err("Try a shorter phrase".into()));
    }

    #[test]
    fn phrase_mode_returns_the_saved_line() {
        let mut recognizer = fake();
        let phrases = PhraseList::from_text("Hi there.\nSee you, Bo!", true);
        speak(&mut recognizer, &phrases, true);
        assert_eq!(wait(&mut recognizer), Ok("See you, Bo!".into()));
    }

    #[test]
    fn a_cancelled_dictation_leaves_nothing_for_the_next() {
        let mut recognizer = fake();
        speak(&mut recognizer, &PhraseList::default(), true);
        recognizer.cancel();
        speak(&mut recognizer, &PhraseList::default(), false);
        assert_eq!(wait(&mut recognizer), Err("Face not visible".into()));
    }

    #[test]
    fn a_model_that_cannot_load_reports_why() {
        let mut recognizer = recognizer(Arc::new(|| Err("bad graph".into())));
        speak(&mut recognizer, &PhraseList::default(), true);
        assert_eq!(wait(&mut recognizer), Err("bad graph".into()));
    }

    #[test]
    fn phrases_split_into_the_longest_subwords() {
        let tokens: Vec<String> = ["<blank>", "▁SEE", "▁", "S", "▁YOU"]
            .map(String::from)
            .to_vec();
        assert_eq!(phrase_ids(&tokens, "See you!"), Some(vec![1, 4]));
        assert_eq!(phrase_ids(&tokens, "zebra"), None);
    }

    #[test]
    fn english_text_is_cased_like_the_swift_app() {
        assert_eq!(format(" WELL I'M HERE ", true), "Well I'm here");
        assert_eq!(format("AND I KNOW", false), "and I know");
    }

    struct RecordingFake {
        seen: Arc<std::sync::Mutex<Vec<i32>>>,
    }

    impl Engine for RecordingFake {
        fn draft(&mut self, _: &[MouthFrame]) -> Result<String, String> {
            Ok("I THINK".into())
        }
        fn read(&mut self, _: &[MouthFrame]) -> Result<String, String> {
            Ok("I THINK SO".into())
        }
        fn match_phrase(
            &mut self,
            _: &[MouthFrame],
            phrases: &[String],
        ) -> Result<Option<usize>, String> {
            Ok(Some(phrases.len() - 1))
        }
        fn set_bonus(&mut self, bonus: Vec<i32>) {
            *self.seen.lock().unwrap() = bonus;
        }
    }

    #[test]
    fn start_stream_forwards_the_bonus() {
        let seen = Arc::new(std::sync::Mutex::new(vec![99]));
        let seen_load = seen.clone();
        let mut recognizer = recognizer(Arc::new(move || {
            Ok(Box::new(RecordingFake {
                seen: seen_load.clone(),
            }) as Box<dyn Engine>)
        }));
        recognizer.set_decode_bonus(vec![0, 1000]);
        speak(&mut recognizer, &PhraseList::default(), true);
        assert_eq!(wait(&mut recognizer), Ok("I think so".into()));
        assert_eq!(*seen.lock().unwrap(), vec![0, 1000]);
    }

    #[test]
    fn learn_off_sends_an_empty_bonus() {
        let seen = Arc::new(std::sync::Mutex::new(vec![99]));
        let seen_load = seen.clone();
        let mut recognizer = recognizer(Arc::new(move || {
            Ok(Box::new(RecordingFake {
                seen: seen_load.clone(),
            }) as Box<dyn Engine>)
        }));
        recognizer.set_decode_bonus(Vec::new());
        speak(&mut recognizer, &PhraseList::default(), true);
        assert_eq!(wait(&mut recognizer), Ok("I think so".into()));
        assert!(seen.lock().unwrap().is_empty());
    }
}
