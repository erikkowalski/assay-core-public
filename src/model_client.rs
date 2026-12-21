//! Streams one chat completion from an OpenAI-compatible server (Ollama, LM Studio,
//! llama.cpp and others all offer this format).
//!
//! The connection is opened by this code to exactly the `SocketAddr` that passed the
//! policy check, and hyper is used only as an HTTP/1 protocol driver on top of it.
//! That is why this client cannot be redirected, resolve a name, or use a proxy:
//! it has no URL to follow, no hostname to look up and no proxy settings to read.
//! A redirect response is just a non-200 status, reported as a failure.
//!
//! **Two ways to send a conversation** (Task 9, Slice 3B-2). `connect_messages` serializes the
//! messages itself, after the connection is open, exactly as before (`run`, `compare` and every
//! agent request that cannot carry file text). `connect_authorized` sends a body that was
//! serialized **before** anything was decided (`encode_messages_within`) and then authorized
//! (`disclosure.rs`): it takes the `AuthorizedRequest` by value and sends that very buffer,
//! unchanged, and sets a `submitted` marker no later than the first moment a byte of it could
//! leave this process.

use crate::config::ModelEntry;
use crate::disclosure::AuthorizedRequest;
use http_body_util::{BodyExt, Full};
use hyper::body::Bytes;
use hyper::body::Incoming;
use hyper::client::conn::http1;
use hyper::header::{ACCEPT, CONTENT_TYPE, HOST};
use hyper::{Method, Request, StatusCode};
use hyper_util::rt::TokioIo;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::fmt;
use std::future::Future;
use std::io;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::{Mutex, PoisonError};
use std::time::Duration;
use tokio::net::TcpStream;
use tokio::time::{Instant, timeout, timeout_at};

/// Time allowed to open the TCP connection.
pub const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
/// Time allowed from sending the request until the first text arrives. Generous,
/// because a local server may have to load the model into memory first.
pub const FIRST_TEXT_TIMEOUT: Duration = Duration::from_secs(120);
/// Longest allowed silence between pieces of the stream once text has started.
pub const IDLE_TIMEOUT: Duration = Duration::from_secs(60);
/// Longest single line accepted from the stream, so a broken server cannot grow memory.
const MAX_LINE_BYTES: usize = 1024 * 1024;

#[derive(Debug, Clone, Copy)]
pub struct Timeouts {
    pub connect: Duration,
    pub first_text: Duration,
    pub idle: Duration,
}

impl Timeouts {
    pub const DEFAULT: Timeouts = Timeouts {
        connect: CONNECT_TIMEOUT,
        first_text: FIRST_TEXT_TIMEOUT,
        idle: IDLE_TIMEOUT,
    };
}

#[derive(Debug)]
pub enum StreamError {
    Connect(io::Error),
    Timeout(&'static str),
    Http(hyper::Error),
    Status(StatusCode),
    Malformed(&'static str),
    Server(String),
    EndedEarly,
    Output(io::Error),
}

impl fmt::Display for StreamError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Connect(error) => write!(f, "cannot connect: {error}"),
            Self::Timeout(stage) => write!(f, "timed out waiting for {stage}"),
            Self::Http(error) => write!(f, "HTTP error: {error}"),
            Self::Status(status) => write!(f, "server returned status {}", status.as_u16()),
            Self::Malformed(what) => write!(f, "malformed stream: {what}"),
            Self::Server(message) => write!(f, "server reported an error: {message}"),
            Self::EndedEarly => f.write_str("stream ended before [DONE]"),
            Self::Output(error) => write!(f, "cannot write output: {error}"),
        }
    }
}

#[derive(Serialize)]
struct ChatRequest<'a> {
    model: &'a str,
    messages: Vec<Message<'a>>,
    stream: bool,
}

impl<'a> ChatRequest<'a> {
    /// The request body for `messages`, for the model `entry` names. Both ways of sending use
    /// this, so their bytes are the same.
    fn of(entry: &'a ModelEntry, messages: &'a [ChatMessage]) -> Self {
        Self {
            model: &entry.model,
            messages: messages
                .iter()
                .map(|message| Message {
                    role: message.role.as_str(),
                    content: &message.content,
                })
                .collect(),
            stream: true,
        }
    }
}

/// Why a body could not be prepared within its limit (Slice 3B-2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EncodeRefusal {
    /// The serialized body would be longer than the limit. Serialization stopped there, so no
    /// complete body exists and its exact length is not known.
    TooLarge,
    /// `serde_json` failed for another reason (not expected for strings).
    Failed,
}

/// A `Vec` that refuses to grow past `limit` bytes, so serializing an oversized conversation
/// stops at the limit instead of building the whole body first.
struct Bounded {
    bytes: Vec<u8>,
    limit: usize,
    over: bool,
}

impl io::Write for Bounded {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if self.bytes.len().saturating_add(buf.len()) > self.limit {
            self.over = true;
            return Err(io::Error::other("over the body limit"));
        }
        self.bytes.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Serializes the request body for `messages` once, at most `limit` bytes (inclusive), with
/// exactly the bytes `connect_messages` would send for the same messages (Slice 3B-2: the body
/// a disclosure decision is about is prepared before the decision). Nothing is connected.
pub(crate) fn encode_messages_within(
    entry: &ModelEntry,
    messages: &[ChatMessage],
    limit: usize,
) -> Result<Bytes, EncodeRefusal> {
    let mut bounded = Bounded {
        bytes: Vec::new(),
        limit,
        over: false,
    };
    match serde_json::to_writer(&mut bounded, &ChatRequest::of(entry, messages)) {
        Ok(()) => Ok(Bytes::from(bounded.bytes)),
        Err(_) if bounded.over => Err(EncodeRefusal::TooLarge),
        Err(_) => Err(EncodeRefusal::Failed),
    }
}

#[derive(Serialize)]
struct Message<'a> {
    role: &'static str,
    content: &'a str,
}

/// Who wrote a message of a conversation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
}

impl Role {
    fn as_str(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
        }
    }
}

/// One message of a conversation sent to the model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: Role,
    pub content: String,
}

impl ChatMessage {
    pub fn new(role: Role, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
        }
    }
}

/// One `data:` line of the stream. Unknown fields are ignored.
#[derive(Deserialize)]
struct ChatChunk {
    #[serde(default)]
    choices: Vec<Choice>,
    error: Option<serde_json::Value>,
}

#[derive(Deserialize)]
struct Choice {
    #[serde(default)]
    delta: Delta,
}

#[derive(Deserialize, Default)]
struct Delta {
    content: Option<String>,
}

type Connection = http1::Connection<TokioIo<TcpStream>, Full<Bytes>>;

/// An open streaming response. Text is pulled out with [`ChatStream::next_text`].
///
/// The stream owns the TCP connection. hyper's connection driver is polled inside
/// this struct's own methods instead of in a background task, so dropping a
/// `ChatStream` closes the socket immediately, before the caller does anything else.
/// That is what lets `run` promise "closed, then recorded".
pub struct ChatStream {
    connection: Pin<Box<Connection>>,
    connection_finished: bool,
    body: Incoming,
    lines: LineBuffer,
    ready: VecDeque<String>,
    /// Bytes of text decoded so far, including pieces still waiting in `ready`.
    decoded_bytes: u64,
    first_text_deadline: Instant,
    idle: Duration,
    text_started: bool,
    done: bool,
}

impl ChatStream {
    /// Connects to exactly `target`, sends one user prompt and waits for a 200 response.
    /// The request body is exactly what it was before conversations existed (`run` and
    /// `compare` use this).
    pub async fn connect(
        target: SocketAddr,
        entry: &ModelEntry,
        prompt: &str,
        timeouts: &Timeouts,
    ) -> Result<Self, StreamError> {
        let messages = [ChatMessage::new(Role::User, prompt)];
        Self::connect_messages(&Dial::Network, target, entry, &messages, timeouts).await
    }

    /// Like `connect`, for a whole conversation (`agent`), dialling through `dial`. The body is
    /// serialized here, after the connection is open, as it always was. **Not for a request that
    /// may carry file text**: those go through `connect_authorized` only.
    pub async fn connect_messages(
        dial: &Dial,
        target: SocketAddr,
        entry: &ModelEntry,
        messages: &[ChatMessage],
        timeouts: &Timeouts,
    ) -> Result<Self, StreamError> {
        let (sender, connection) = open_connection(dial, target, timeouts).await?;
        let body = serde_json::to_vec(&ChatRequest::of(entry, messages))
            .map_err(|_| StreamError::Malformed("request could not be encoded"))?;
        let mut unused = false;
        Self::exchange(
            sender,
            connection,
            target,
            &entry.path,
            Bytes::from(body),
            timeouts,
            &mut unused,
        )
        .await
    }

    /// Sends one **authorized** disclosure-bearing request (Slice 3B-2): the body prepared and
    /// authorized before anything was connected, to exactly the address and path in its
    /// recipient binding. The authorization is used up. `submitted` is set to `true` just before
    /// the first point at which a byte of the request could be written (the connection and the
    /// HTTP/1 handshake send nothing); a `false` afterwards means no byte of it was written.
    /// A `true` does not mean any byte arrived.
    pub(crate) async fn connect_authorized(
        dial: &Dial,
        request: AuthorizedRequest,
        timeouts: &Timeouts,
        submitted: &mut bool,
    ) -> Result<Self, StreamError> {
        let (target, endpoint_path, body) = request.into_transport();
        let (sender, connection) = open_connection(dial, target, timeouts).await?;
        Self::exchange(
            sender,
            connection,
            target,
            &endpoint_path,
            body,
            timeouts,
            submitted,
        )
        .await
    }

    /// Sends `body` on an open connection and waits for a 200 response.
    async fn exchange(
        mut sender: http1::SendRequest<Full<Bytes>>,
        connection: Connection,
        target: SocketAddr,
        endpoint_path: &str,
        body: Bytes,
        timeouts: &Timeouts,
        submitted: &mut bool,
    ) -> Result<Self, StreamError> {
        let mut connection = Box::pin(connection);
        let mut connection_finished = false;
        let request = Request::builder()
            .method(Method::POST)
            .uri(endpoint_path)
            .header(HOST, target.to_string())
            .header(CONTENT_TYPE, "application/json")
            .header(ACCEPT, "text/event-stream")
            .body(Full::new(body))
            .map_err(|_| StreamError::Malformed("request could not be built"))?;

        // One deadline covers everything until the first text: response headers, then
        // any silence while the model loads. After that, the idle timeout applies.
        let first_text_deadline = Instant::now() + timeouts.first_text;
        // From here on, polling the connection may write the request: conservatively marked
        // before the first poll.
        *submitted = true;
        let response = with_connection(
            &mut connection,
            &mut connection_finished,
            timeout_at(first_text_deadline, sender.send_request(request)),
        )
        .await?
        .map_err(|_| StreamError::Timeout("the first response"))?
        .map_err(StreamError::Http)?;
        if response.status() != StatusCode::OK {
            return Err(StreamError::Status(response.status()));
        }

        Ok(Self {
            connection,
            connection_finished,
            body: response.into_body(),
            lines: LineBuffer::default(),
            ready: VecDeque::new(),
            decoded_bytes: 0,
            first_text_deadline,
            idle: timeouts.idle,
            text_started: false,
            done: false,
        })
    }

    /// Bytes of answer text decoded so far. One network chunk can hold several pieces;
    /// they are all counted here as soon as they are decoded, even though `next_text`
    /// hands them out one at a time.
    pub fn decoded_bytes(&self) -> u64 {
        self.decoded_bytes
    }

    /// The next piece of text, or `None` once the server has sent `[DONE]`.
    pub async fn next_text(&mut self) -> Result<Option<String>, StreamError> {
        loop {
            if let Some(text) = self.ready.pop_front() {
                return Ok(Some(text));
            }
            if self.done {
                return Ok(None);
            }
            let deadline = if self.text_started {
                Instant::now() + self.idle
            } else {
                self.first_text_deadline
            };
            let next = with_connection(
                &mut self.connection,
                &mut self.connection_finished,
                timeout_at(deadline, self.body.frame()),
            )
            .await?;
            let frame = match next {
                Err(_) if self.text_started => {
                    return Err(StreamError::Timeout("more of the stream"));
                }
                Err(_) => return Err(StreamError::Timeout("the first text")),
                Ok(None) => return Err(StreamError::EndedEarly),
                Ok(Some(frame)) => frame.map_err(StreamError::Http)?,
            };
            let Ok(data) = frame.into_data() else {
                continue; // trailers carry no text
            };
            self.lines.push(&data);
            while let Some(line) = self.lines.next_line()? {
                match parse_line(&line)? {
                    Line::Ignore => {}
                    Line::Done => {
                        self.done = true;
                        break;
                    }
                    Line::Text(text) => {
                        self.text_started = true;
                        self.decoded_bytes += text.len() as u64;
                        self.ready.push_back(text);
                    }
                }
            }
        }
    }
}

/// Opens the TCP connection to exactly `target` (through `dial`) and does the HTTP/1
/// handshake, each bounded by the connect timeout. Nothing of any request is written here.
async fn open_connection(
    dial: &Dial,
    target: SocketAddr,
    timeouts: &Timeouts,
) -> Result<(http1::SendRequest<Full<Bytes>>, Connection), StreamError> {
    let tcp = timeout(timeouts.connect, dial.open(target))
        .await
        .map_err(|_| StreamError::Timeout("the connection"))?
        .map_err(StreamError::Connect)?;
    timeout(timeouts.connect, http1::handshake(TokioIo::new(tcp)))
        .await
        .map_err(|_| StreamError::Timeout("the connection"))?
        .map_err(StreamError::Http)
}

/// How a `ChatStream` gets its TCP connection. The program always passes `Network`.
pub enum Dial {
    /// A real connection to exactly the approved address.
    Network,
    /// For tests: each address passed to `open` is written down and refused before any socket
    /// exists, so a test can count the dial attempts made through this `Dial`. It observes and
    /// blocks only those; it is not a network confinement for anything else.
    Recorder(Mutex<Vec<SocketAddr>>),
}

impl Dial {
    pub fn recorder() -> Self {
        Dial::Recorder(Mutex::new(Vec::new()))
    }

    /// Every address a dial was attempted to, in order (always empty for `Network`).
    pub fn attempts(&self) -> Vec<SocketAddr> {
        match self {
            Dial::Network => Vec::new(),
            Dial::Recorder(list) => list.lock().unwrap_or_else(PoisonError::into_inner).clone(),
        }
    }

    /// Opens the TCP connection to exactly `target`. The only dial in the code that talks to
    /// model servers (a unit test below checks that).
    async fn open(&self, target: SocketAddr) -> io::Result<TcpStream> {
        match self {
            Dial::Network => TcpStream::connect(target).await,
            Dial::Recorder(list) => {
                list.lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .push(target);
                // A kind a closed loopback port never gives, so a test can tell the two apart.
                Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "refused by the dial recorder",
                ))
            }
        }
    }
}

/// Waits for `work` while also polling hyper's connection driver, which must run for
/// the request and response bytes to move. If the connection fails first, that error
/// is returned; if it finishes cleanly first, `work` is awaited on its own.
async fn with_connection<F: Future>(
    connection: &mut Pin<Box<Connection>>,
    finished: &mut bool,
    work: F,
) -> Result<F::Output, StreamError> {
    tokio::pin!(work);
    if !*finished {
        tokio::select! {
            output = &mut work => return Ok(output),
            result = connection.as_mut() => {
                *finished = true;
                result.map_err(StreamError::Http)?;
            }
        }
    }
    Ok(work.await)
}

/// Collects bytes and hands back complete lines.
#[derive(Default)]
struct LineBuffer {
    pending: Vec<u8>,
}

impl LineBuffer {
    fn push(&mut self, data: &[u8]) {
        self.pending.extend_from_slice(data);
    }

    /// The next complete line, or `None` if more bytes are needed. Fails if the
    /// unfinished line has grown past the limit.
    fn next_line(&mut self) -> Result<Option<String>, StreamError> {
        let Some(end) = self.pending.iter().position(|&byte| byte == b'\n') else {
            if self.pending.len() > MAX_LINE_BYTES {
                return Err(StreamError::Malformed("line too long"));
            }
            return Ok(None);
        };
        if end > MAX_LINE_BYTES {
            return Err(StreamError::Malformed("line too long"));
        }
        let mut line: Vec<u8> = self.pending.drain(..=end).collect();
        line.pop(); // the '\n'
        if line.last() == Some(&b'\r') {
            line.pop();
        }
        String::from_utf8(line)
            .map(Some)
            .map_err(|_| StreamError::Malformed("line is not UTF-8"))
    }
}

#[derive(Debug, PartialEq)]
enum Line {
    Ignore,
    Text(String),
    Done,
}

/// Server-sent events: only `data:` lines matter; blank lines, comments (`:`) and
/// other fields such as `event:` are ignored.
fn parse_line(line: &str) -> Result<Line, StreamError> {
    let Some(payload) = line.strip_prefix("data:") else {
        return Ok(Line::Ignore);
    };
    let payload = payload.trim_start();
    if payload == "[DONE]" {
        return Ok(Line::Done);
    }
    let chunk: ChatChunk = serde_json::from_str(payload)
        .map_err(|_| StreamError::Malformed("data line is not valid JSON"))?;
    if let Some(error) = chunk.error {
        return Err(StreamError::Server(error.to_string()));
    }
    let text: String = chunk
        .choices
        .into_iter()
        .take(1)
        .filter_map(|choice| choice.delta.content)
        .collect();
    Ok(if text.is_empty() {
        Line::Ignore
    } else {
        Line::Text(text)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_stream_lines() {
        assert_eq!(parse_line("").unwrap(), Line::Ignore);
        assert_eq!(parse_line(": keep-alive").unwrap(), Line::Ignore);
        assert_eq!(parse_line("event: message").unwrap(), Line::Ignore);
        assert_eq!(parse_line("data: [DONE]").unwrap(), Line::Done);
        assert_eq!(
            parse_line(r#"data: {"choices":[{"delta":{"content":"Hi"}}]}"#).unwrap(),
            Line::Text("Hi".to_owned())
        );
        assert_eq!(
            parse_line(r#"data: {"choices":[{"delta":{"role":"assistant"}}]}"#).unwrap(),
            Line::Ignore
        );
        assert!(matches!(
            parse_line("data: {oops"),
            Err(StreamError::Malformed(_))
        ));
        assert!(matches!(
            parse_line(r#"data: {"error":{"message":"model not found"}}"#),
            Err(StreamError::Server(_))
        ));
    }

    #[test]
    fn splits_lines_across_chunks() {
        let mut lines = LineBuffer::default();
        lines.push(b"data: a\r\nda");
        assert_eq!(lines.next_line().unwrap().as_deref(), Some("data: a"));
        assert_eq!(lines.next_line().unwrap(), None);
        lines.push(b"ta: b\n");
        assert_eq!(lines.next_line().unwrap().as_deref(), Some("data: b"));
    }

    #[test]
    fn rejects_an_endless_line() {
        let mut lines = LineBuffer::default();
        lines.push(&vec![b'x'; MAX_LINE_BYTES + 1]);
        assert!(matches!(
            lines.next_line(),
            Err(StreamError::Malformed("line too long"))
        ));
    }

    #[test]
    fn rejects_an_oversized_line_even_when_it_ends() {
        let mut lines = LineBuffer::default();
        lines.push(&vec![b'x'; MAX_LINE_BYTES + 1]);
        lines.push(b"\n");
        assert!(matches!(
            lines.next_line(),
            Err(StreamError::Malformed("line too long"))
        ));
    }

    /// Every dial goes through `Dial::open`, so a dial recorder sees every attempt, and no model
    /// address is ever looked up by name. Scans the sources that talk to model servers (the
    /// Slice 1 probe in `sandbox.rs` is governed separately). The words are split so this test
    /// does not find itself.
    #[test]
    fn the_client_dials_in_one_place_and_never_resolves_a_name() {
        let sources = [
            ("model_client.rs", include_str!("model_client.rs")),
            ("run.rs", include_str!("run.rs")),
            ("compare.rs", include_str!("compare.rs")),
            ("agent.rs", include_str!("agent.rs")),
            ("disclosure.rs", include_str!("disclosure.rs")),
            ("policy.rs", include_str!("policy.rs")),
            ("main.rs", include_str!("main.rs")),
        ];
        let connect = ["TcpStream", "::connect("].concat();
        let mut dials = Vec::new();
        for (name, text) in sources {
            for (number, line) in text.lines().enumerate() {
                if line.contains(&connect) {
                    dials.push((name, number + 1, line.trim().to_owned()));
                }
                for resolve in [
                    ["lookup", "_host"].concat(),
                    ["ToSocket", "Addrs"].concat(),
                    ["to_socket", "_addrs"].concat(),
                ] {
                    assert!(!line.contains(&resolve), "{name}:{}: {line}", number + 1);
                }
            }
        }
        assert_eq!(dials.len(), 1, "{dials:?}");
        assert_eq!(dials[0].0, "model_client.rs");
        assert_eq!(
            dials[0].2,
            ["Dial::Network => TcpStream", "::connect(target).await,"].concat()
        );
    }
}
