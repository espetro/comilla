//! Port of `LiveWords` in `Sources/Comilla/Recognizer.swift`.

/// Each read covers the utterance from its start. Write only words that agree across reads.
/// Wait for more context before writing the last word.
#[derive(Debug, Clone, Default)]
pub struct LiveWords {
    previous: Vec<String>,
    written: Vec<String>,
    prior_agreement: usize,
}

impl LiveWords {
    /// The words of the newest reading that have not been written.
    pub fn draft(&self) -> String {
        self.previous
            .get(self.written.len()..)
            .unwrap_or_default()
            .join(" ")
    }

    /// Takes a reading and returns the words to write now. A final reading ends the utterance.
    pub fn update(&mut self, text: &str, is_final: bool) -> String {
        let words: Vec<String> = text.split_whitespace().map(String::from).collect();
        let agreed = self
            .previous
            .iter()
            .zip(&words)
            .take_while(|(a, b)| a == b)
            .count();
        let chunk = self.confirm(&words, agreed, is_final);
        if is_final {
            *self = Self::default();
        } else if self.previous != words {
            // A repeated guess adds no new evidence. If a word changed, wait for another
            // distinct reading to confirm it.
            self.prior_agreement = if self.previous.is_empty() {
                words.len()
            } else {
                agreed
            };
            self.previous = words;
        }
        chunk
    }

    fn confirm(&mut self, words: &[String], agreed: usize, is_final: bool) -> String {
        if !is_final
            && !(words.len() > self.previous.len() && words.starts_with(&self.written) && agreed >= 2)
        {
            return String::new();
        }
        let end = if is_final {
            words.len()
        } else {
            self.prior_agreement
                .min(agreed)
                .min(self.previous.len().saturating_sub(1))
        };
        let start = self.boundary(words);
        if start >= end {
            return String::new();
        }
        self.written = words[..end].to_vec();
        words[start..end].join(" ")
    }

    /// A later read can add or remove words before the last word we typed. Find the closest
    /// prefix by edit distance. Never edit the user's text.
    fn boundary(&self, words: &[String]) -> usize {
        if words.starts_with(&self.written) {
            return self.written.len();
        }
        let mut costs: Vec<usize> = (0..=words.len()).collect();
        for word in &self.written {
            let mut next = vec![costs[0] + 1];
            for (i, candidate) in words.iter().enumerate() {
                let replace = costs[i] + usize::from(word != candidate);
                next.push(replace.min(costs[i + 1] + 1).min(next[i] + 1));
            }
            costs = next;
        }
        (0..costs.len())
            .min_by_key(|&i| {
                let anchored = i > 0 && Some(&words[i - 1]) == self.written.last();
                (costs[i], !anchored, i.abs_diff(self.written.len()))
            })
            .unwrap_or(self.written.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The cases of `LiveWordsTests` in `Tests/ComillaTests/RecordingTests.swift`.

    #[test]
    fn confirms_words_and_flushes_only_the_unwritten_suffix() {
        let mut words = LiveWords::default();
        assert_eq!(words.update("I have a", false), "");
        assert_eq!(words.draft(), "I have a");
        assert_eq!(words.update("I have a plan", false), "I have");
        assert_eq!(words.draft(), "a plan");
        assert_eq!(words.update("I have a plan", false), "");
        assert_eq!(words.update("I have a plan for you", false), "a");
        assert_eq!(words.update("I have a plan for you", true), "plan for you");
        assert_eq!(words.draft(), "");
        assert_eq!(words.update("again", true), "again");
    }

    #[test]
    fn waits_for_an_unstable_opening_to_settle() {
        let mut words = LiveWords::default();
        assert_eq!(words.update("Vamos por la", false), "");
        assert_eq!(words.update("Vamos en el tren", false), "");
        assert_eq!(words.update("Vamos en el tren de", false), "Vamos");
        assert_eq!(words.update("Vamos en el tren de mañana", false), "en el tren");
        assert_eq!(words.update("Vamos en el tren de mañana", true), "de mañana");
    }

    #[test]
    fn identical_drafts_do_not_confirm_a_changed_word() {
        let mut words = LiveWords::default();
        words.update("I need a", false);
        assert_eq!(words.update("I need a car", false), "I need");
        assert_eq!(words.update("I need a card for", false), "a");
        assert_eq!(words.update("I need a card for", false), "");
        assert_eq!(words.update("I need a card for tomorrow", false), "");
        assert_eq!(words.draft(), "card for tomorrow");
        assert_eq!(
            words.update("I need a car for tomorrow", true),
            "car for tomorrow"
        );
    }

    #[test]
    fn inserted_or_removed_words_do_not_repeat_the_last_typed_word() {
        for (start, end) in [
            ("We can call today", "We can still call today"),
            ("We can still call today", "We can call today"),
        ] {
            let mut words = LiveWords::default();
            words.update(start, false);
            let first = words.update(&format!("{start} if"), false);
            assert!(first.ends_with("call"), "{first}");
            assert_eq!(words.update(end, true), "today");
        }
    }

    #[test]
    fn preserves_deliberate_repetitions() {
        let mut words = LiveWords::default();
        words.update("I think so", false);
        assert_eq!(words.update("I think so so", false), "I think");
        assert_eq!(words.update("I think so so much", true), "so so much");
        assert_eq!(words.update("I think so", true), "I think so");
    }
}
