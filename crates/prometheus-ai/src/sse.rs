//! Incremental Server-Sent Events parsing.
//!
//! Follows the WHATWG event-stream format: `event:` and `data:` fields, `:` comments, and LF,
//! CRLF or CR line endings, split across chunks at any byte. One deviation: an event still open
//! when the stream ends is dispatched rather than dropped, because some OpenAI-compatible servers
//! omit the final blank line.

use crate::Error;

/// One dispatched event.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Event {
    /// The `event:` field, when the server named the event.
    pub name: Option<String>,
    /// The `data:` lines, joined with `\n`.
    pub data: String,
}

/// The most one line or one event may hold. A stream that never ends a line would otherwise grow
/// without bound: bytes alone, unlike events, never end a stall.
const MAX_BUFFERED: usize = 32 * 1024 * 1024;

/// Splits a byte stream into events. Feed chunks as they arrive.
#[derive(Debug, Default)]
pub struct Parser {
    line: Vec<u8>,
    after_cr: bool,
    name: Option<String>,
    data: String,
    has_data: bool,
}

impl Parser {
    /// Parses `bytes` and appends every completed event to `out`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Protocol`] when a line is not valid UTF-8.
    pub fn feed(&mut self, bytes: &[u8], out: &mut Vec<Event>) -> Result<(), Error> {
        let mut rest = bytes;
        while let Some(&first) = rest.first() {
            // The `\n` of a `\r\n` pair ends no line of its own; any other byte clears the mark.
            if std::mem::take(&mut self.after_cr) && first == b'\n' {
                rest = &rest[1..];
                continue;
            }
            // Whole slices between line ends, found a word at a time: most bytes of a stream are
            // line content, and pushing them one by one costs more than finding the ends.
            let Some(end) = memchr::memchr2(b'\n', b'\r', rest) else {
                return self.append(rest);
            };
            self.append(&rest[..end])?;
            self.after_cr = rest[end] == b'\r';
            self.end_line(out)?;
            rest = &rest[end + 1..];
        }
        Ok(())
    }

    /// Adds `piece` to the line being read.
    fn append(&mut self, piece: &[u8]) -> Result<(), Error> {
        if self.line.len() + piece.len() > MAX_BUFFERED {
            return Err(Error::Protocol(
                "an event-stream line is longer than any server sends".to_owned(),
            ));
        }
        self.line.extend_from_slice(piece);
        Ok(())
    }

    /// Ends the stream, dispatching an event that is still open.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Protocol`] when the last line is not valid UTF-8.
    pub fn finish(&mut self, out: &mut Vec<Event>) -> Result<(), Error> {
        if !self.line.is_empty() {
            self.end_line(out)?;
        }
        self.dispatch(out);
        Ok(())
    }

    /// Handles the line in `self.line`, which keeps its capacity for the next one.
    fn end_line(&mut self, out: &mut Vec<Event>) -> Result<(), Error> {
        // Taken out so the line can be read while the fields are written; put back, emptied.
        let mut bytes = std::mem::take(&mut self.line);
        let result = self.handle_line(&bytes, out);
        bytes.clear();
        self.line = bytes;
        result
    }

    fn handle_line(&mut self, bytes: &[u8], out: &mut Vec<Event>) -> Result<(), Error> {
        let line = std::str::from_utf8(bytes)
            .map_err(|_| Error::Protocol("an event-stream line is not UTF-8".to_owned()))?;
        if line.is_empty() {
            self.dispatch(out);
            return Ok(());
        }
        if line.starts_with(':') {
            return Ok(());
        }
        let (field, value) = line.split_once(':').map_or((line, ""), |(field, value)| {
            (field, value.strip_prefix(' ').unwrap_or(value))
        });
        match field {
            "event" => self.name = Some(value.to_owned()),
            "data" => {
                if self.has_data {
                    self.data.push('\n');
                }
                if self.data.len() + value.len() > MAX_BUFFERED {
                    return Err(Error::Protocol(
                        "an event-stream event is larger than any server sends".to_owned(),
                    ));
                }
                self.data.push_str(value);
                self.has_data = true;
            }
            _ => {}
        }
        Ok(())
    }

    fn dispatch(&mut self, out: &mut Vec<Event>) {
        if std::mem::take(&mut self.has_data) {
            out.push(Event {
                name: self.name.take(),
                data: std::mem::take(&mut self.data),
            });
        } else {
            self.name = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(chunks: &[&[u8]]) -> Vec<Event> {
        let mut parser = Parser::default();
        let mut events = Vec::new();
        for chunk in chunks {
            parser.feed(chunk, &mut events).expect("valid stream");
        }
        parser.finish(&mut events).expect("valid stream");
        events
    }

    #[test]
    fn a_stream_that_never_ends_a_line_is_refused_instead_of_buffered_forever() {
        let mut parser = Parser::default();
        let mut events = Vec::new();
        let chunk = vec![b'a'; 1024 * 1024];
        let refused = (0..40).any(|_| parser.feed(&chunk, &mut events).is_err());
        assert!(refused);
    }

    fn event(name: Option<&str>, data: &str) -> Event {
        Event {
            name: name.map(str::to_owned),
            data: data.to_owned(),
        }
    }

    #[test]
    fn parses_named_events_comments_and_multiline_data() {
        let stream = b": keep-alive\nevent: ping\ndata: {}\n\ndata: one\ndata:two\n\n";
        assert_eq!(
            parse(&[stream]),
            [event(Some("ping"), "{}"), event(None, "one\ntwo")]
        );
    }

    #[test]
    fn accepts_crlf_and_cr_line_endings() {
        let stream = b"event: a\r\ndata: 1\r\n\r\nevent: b\rdata: 2\r\r";
        assert_eq!(
            parse(&[stream]),
            [event(Some("a"), "1"), event(Some("b"), "2")]
        );
    }

    #[test]
    fn events_are_the_same_at_every_chunk_boundary() {
        let stream = "event: delta\r\ndata: {\"text\":\"héllo → wörld\"}\r\n\r\ndata: [DONE]\n\n";
        let whole = parse(&[stream.as_bytes()]);
        let bytes = stream.as_bytes();
        for split in 0..=bytes.len() {
            assert_eq!(
                parse(&[&bytes[..split], &bytes[split..]]),
                whole,
                "split at byte {split}"
            );
        }
    }

    #[test]
    fn every_line_ending_and_every_split_give_the_same_events() {
        // `\n`, `\r`, `\r\n`, a lone `\r` before data, comments, blank lines, no space after the colon.
        let stream = b"event: a\r\ndata: 1\rdata: 2\n\r\n: comment\ndata:3\r\r\n\ndata: 4\n\n\n\rdata: 5\r\n\r\n";
        let whole = parse(&[stream]);
        assert_eq!(whole.len(), 4, "{whole:?}");
        for split in 0..=stream.len() {
            assert_eq!(
                parse(&[&stream[..split], &stream[split..]]),
                whole,
                "split at {split}"
            );
        }
        let bytewise: Vec<&[u8]> = stream.chunks(1).collect();
        assert_eq!(parse(&bytewise), whole);
        for size in 2..9 {
            let chunks: Vec<&[u8]> = stream.chunks(size).collect();
            assert_eq!(parse(&chunks), whole, "chunks of {size}");
        }
    }

    #[test]
    fn an_unterminated_final_event_is_dispatched() {
        assert_eq!(parse(&[b"data: [DONE]"]), [event(None, "[DONE]")]);
    }

    #[test]
    fn a_name_without_data_is_not_dispatched() {
        assert_eq!(
            parse(&[b"event: lonely\n\ndata: x\n\n"]),
            [event(None, "x")]
        );
    }
}
