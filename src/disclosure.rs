//! Permissioned model disclosure (Task 9, Slice 3B-2; EXPERIMENTAL): the one read result of a
//! session may be sent to the session's own model, and only because the operator said so on
//! the command line (`--disclose-read-to NAME`, NAME being the session's model).
//!
//! **What this module holds.**
//! - `RecipientBinding`: who may receive the text, fixed when the grant is made: the configured
//!   model name, the model identifier sent in the body, the socket address that passed
//!   `policy.rs` and the HTTP endpoint path. Checked again, all four fields, before every
//!   request that may carry the text.
//! - `DisclosureGrant`: the operator's grant, made only by `DisclosureGrant::for_session`.
//! - `Conversation`: the model-bound history and its disclosure state, which only moves forward
//!   (no grant, then granted, then **bearing**) and never resets. Once the framed file text is in
//!   the history, the plain messages can no longer be had (`plain` returns `None`): every later
//!   request must be prepared, authorized and sent through `connect_authorized`.
//! - `PreparedRequest` -> (confirmed `disclosure_decision`, `audit.rs`) -> `AuthorizedRequest`:
//!   a request body serialized **before** anything is decided, and the consuming authorization
//!   to send exactly that buffer.
//!
//! **What it does not do.** It does not authenticate the process listening on the address, and a
//! loopback address does not establish local inference: the service may keep, log or forward
//! what it receives. It does not track what the model derived from the text: every request after
//! the text entered the history is treated as possibly carrying it. Message roles, markers and
//! the framing words are labels, not a defence against prompt injection; what the model may do
//! is fixed by the operator's grants, whatever the text says.

use crate::audit::DisclosureReceipt;
use crate::config::{Config, ModelEntry};
use crate::fs_exec::FileText;
use crate::fs_policy::ActionRef;
use crate::model_client::{ChatMessage, EncodeRefusal, Role, encode_messages_within};
use crate::policy::{Decision, authorize};
use hyper::body::Bytes;
use std::fmt;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, Ordering};

/// Most bytes of the serialized JSON body of one request that may carry file text (JSON
/// escaping and the framing included). Owner decision, Slice 3B-2.
pub const MAX_DISCLOSURE_REQUEST_BYTES: usize = 512 * 1024;

/// The limit actually applied to the body of one disclosure-bearing request, and recorded in
/// the `disclosure_grant`: the caller's limit, never above `MAX_DISCLOSURE_REQUEST_BYTES`. A
/// smaller limit is kept as it is; a larger one cannot raise the ceiling (Round 1 finding).
pub fn effective_request_limit(requested: usize) -> usize {
    requested.min(MAX_DISCLOSURE_REQUEST_BYTES)
}
/// Longest endpoint path a disclosure recipient may have.
const MAX_ENDPOINT_PATH_BYTES: usize = 256;
/// Longest model identifier a disclosure recipient may have.
const MAX_MODEL_ID_BYTES: usize = 256;

/// The one recipient a session's read result may be sent to. Every field is configuration
/// metadata (identifying, not secret: `for_session` refuses an endpoint path or model
/// identifier that could carry more, such as a query string). Fields are private.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecipientBinding {
    name: String,
    model: String,
    target: SocketAddr,
    endpoint_path: String,
}

impl RecipientBinding {
    fn of(name: &str, target: SocketAddr, entry: &ModelEntry) -> Self {
        Self {
            name: name.to_owned(),
            model: entry.model.clone(),
            target,
            endpoint_path: entry.path.clone(),
        }
    }

    /// The configured model name (the `--model` and `--disclose-read-to` value).
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The model identifier sent in the request body.
    pub fn model(&self) -> &str {
        &self.model
    }

    /// The exact address that passed `policy.rs`.
    pub fn target(&self) -> SocketAddr {
        self.target
    }

    /// The HTTP path requests are sent to.
    pub fn endpoint_path(&self) -> &str {
        &self.endpoint_path
    }

    /// Whether `name`, `target` and `entry` (what `authorize` gives for this request) are this
    /// recipient, field by field; the first field that differs otherwise.
    pub(crate) fn check(
        &self,
        name: &str,
        target: SocketAddr,
        entry: &ModelEntry,
    ) -> Result<(), RecipientMismatch> {
        if name != self.name {
            Err(RecipientMismatch::Name)
        } else if entry.model != self.model {
            Err(RecipientMismatch::Model)
        } else if target != self.target {
            Err(RecipientMismatch::Target)
        } else if entry.path != self.endpoint_path {
            Err(RecipientMismatch::EndpointPath)
        } else {
            Ok(())
        }
    }
}

/// Which binding field differed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RecipientMismatch {
    Name,
    Model,
    Target,
    EndpointPath,
}

impl RecipientMismatch {
    /// The fixed reason written in the `disclosure_decision` deny.
    pub(crate) fn reason(self) -> &'static str {
        match self {
            Self::Name => "recipient_name_changed",
            Self::Model => "recipient_model_changed",
            Self::Target => "recipient_address_changed",
            Self::EndpointPath => "recipient_endpoint_changed",
        }
    }
}

/// Why a disclosure grant was refused. Nothing was recorded or connected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GrantRefusal {
    /// The recipient's name is empty (Round 1 finding: a configuration may have an empty model
    /// key, and `--model ""` would otherwise match it).
    EmptyRecipient,
    /// `--disclose-read-to` named another model than `--model`.
    NotTheSessionModel,
    /// `policy.rs` does not allow the model (unknown, not a loopback IP:port, port 0).
    NotAllowed(&'static str),
    /// The endpoint path is not a plain path (only letters, digits, `/ - . _ ~`, at most 256
    /// bytes): a query, fragment, user part or escape could carry credentials into the record.
    UnsafeEndpointPath,
    /// The model identifier is empty, too long or has characters other than printable ASCII.
    UnsafeModelId,
}

impl fmt::Display for GrantRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyRecipient => f.write_str(
                "refused: --disclose-read-to must name a model: an empty name cannot be a disclosure recipient",
            ),
            Self::NotTheSessionModel => f.write_str(
                "refused: --disclose-read-to must name the session's own model (the --model value), exactly",
            ),
            Self::NotAllowed(reason) => write!(
                f,
                "refused: the disclosure recipient is not an allowed model ({reason})"
            ),
            Self::UnsafeEndpointPath => f.write_str(
                "refused: the disclosure recipient's endpoint path must be a plain path (letters, digits and / - . _ ~ only, at most 256 bytes)",
            ),
            Self::UnsafeModelId => f.write_str(
                "refused: the disclosure recipient's model identifier must be printable ASCII, at most 256 bytes",
            ),
        }
    }
}

/// The operator's grant to send the session's one read result to one recipient. Made only by
/// `for_session`; not `Clone`.
#[derive(Debug)]
pub struct DisclosureGrant {
    recipient: RecipientBinding,
}

impl DisclosureGrant {
    /// The grant for `recipient`, which must be a non-empty name, exactly `session_model`, and
    /// allowed by `policy.rs` in `config`, with a plain endpoint path and a printable model
    /// identifier.
    pub fn for_session(
        config: &Config,
        session_model: &str,
        recipient: &str,
    ) -> Result<Self, GrantRefusal> {
        if recipient.is_empty() {
            return Err(GrantRefusal::EmptyRecipient);
        }
        if recipient != session_model {
            return Err(GrantRefusal::NotTheSessionModel);
        }
        let (target, entry) = match authorize(config, recipient) {
            Decision::Allow { target, entry } => (target, entry),
            Decision::Deny { reason, .. } => return Err(GrantRefusal::NotAllowed(reason)),
        };
        let path = entry.path.as_str();
        let plain = path.starts_with('/')
            && path.len() <= MAX_ENDPOINT_PATH_BYTES
            && path.bytes().all(|b| {
                b.is_ascii_alphanumeric() || matches!(b, b'/' | b'-' | b'.' | b'_' | b'~')
            });
        if !plain {
            return Err(GrantRefusal::UnsafeEndpointPath);
        }
        let model = entry.model.as_str();
        if model.is_empty()
            || model.len() > MAX_MODEL_ID_BYTES
            || !model.bytes().all(|b| b.is_ascii_graphic())
        {
            return Err(GrantRefusal::UnsafeModelId);
        }
        Ok(Self {
            recipient: RecipientBinding::of(recipient, target, entry),
        })
    }

    pub fn recipient(&self) -> &RecipientBinding {
        &self.recipient
    }
}

/// The text contained the framing boundary, so it was not framed or sent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FramingCollision;

/// Which request may carry the file text, and from which read: correlation labels for the
/// records (never credentials) plus the recipient. Metadata only.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Carrying {
    agent_id: String,
    turn: u32,
    request_id: String,
    transmission: u32,
    source_action_id: String,
    recipient: RecipientBinding,
    content_bytes: u64,
}

impl Carrying {
    /// Request `turn` of session `agent_id` (request id `<agent_id>-<turn>`, as every agent
    /// request), the `transmission`th that may carry the text of the read `source`.
    pub(crate) fn new(
        agent_id: &str,
        turn: u32,
        transmission: u32,
        source: &ActionRef,
        recipient: &RecipientBinding,
        content_bytes: u64,
    ) -> Self {
        Self {
            agent_id: agent_id.to_owned(),
            turn,
            request_id: format!("{agent_id}-{turn}"),
            transmission,
            source_action_id: source.action_id().to_owned(),
            recipient: recipient.clone(),
            content_bytes,
        }
    }

    pub(crate) fn agent_id(&self) -> &str {
        &self.agent_id
    }
    pub(crate) fn turn(&self) -> u32 {
        self.turn
    }
    pub(crate) fn request_id(&self) -> &str {
        &self.request_id
    }
    pub(crate) fn transmission(&self) -> u32 {
        self.transmission
    }
    pub(crate) fn source_action_id(&self) -> &str {
        &self.source_action_id
    }
    pub(crate) fn recipient(&self) -> &RecipientBinding {
        &self.recipient
    }
    pub(crate) fn content_bytes(&self) -> u64 {
        self.content_bytes
    }
}

/// Unique per prepared request in this process, so a receipt can name exactly one.
static NEXT_SERIAL: AtomicU64 = AtomicU64::new(1);

/// A request body serialized for one request that may carry the file text, before any
/// decision. Not `Clone`; its `Debug` form shows only metadata and the body's length.
pub(crate) struct PreparedRequest {
    serial: u64,
    carrying: Carrying,
    body: Bytes,
}

impl fmt::Debug for PreparedRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "PreparedRequest({}, transmission {}, {} body bytes)",
            self.carrying.request_id,
            self.carrying.transmission,
            self.body.len()
        )
    }
}

impl PreparedRequest {
    pub(crate) fn serial(&self) -> u64 {
        self.serial
    }
    pub(crate) fn carrying(&self) -> &Carrying {
        &self.carrying
    }
    pub(crate) fn body_bytes(&self) -> u64 {
        u64::try_from(self.body.len()).unwrap_or(u64::MAX)
    }

    /// Turns this prepared request into the authorization to send it, if `receipt` (from a
    /// confirmed `disclosure_decision` allow) is for **this** prepared request: the same serial,
    /// the same session, request, transmission, source read and recipient, and the same body
    /// length. Both are used up either way. The byte count is descriptive; what binds the body
    /// is the serial, and the body itself is moved, not copied or rebuilt.
    pub(crate) fn authorize(
        self,
        receipt: DisclosureReceipt,
    ) -> Result<AuthorizedRequest, DisclosureBindingError> {
        if receipt.serial() != self.serial
            || receipt.carrying() != &self.carrying
            || receipt.body_bytes() != self.body_bytes()
        {
            return Err(DisclosureBindingError);
        }
        Ok(AuthorizedRequest {
            serial: self.serial,
            target: self.carrying.recipient.target,
            endpoint_path: self.carrying.recipient.endpoint_path,
            body: self.body,
        })
    }
}

/// The receipt was not for this prepared request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DisclosureBindingError;

/// The authorization to send one prepared request, once: the address and path of its recipient
/// and the very body that was prepared and recorded. Used up by `ChatStream::connect_authorized`
/// (the only caller of `into_transport`). Its `Debug` form shows only metadata.
pub(crate) struct AuthorizedRequest {
    serial: u64,
    target: SocketAddr,
    endpoint_path: String,
    body: Bytes,
}

impl fmt::Debug for AuthorizedRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "AuthorizedRequest(#{}, {}{}, {} body bytes)",
            self.serial,
            self.target,
            self.endpoint_path,
            self.body.len()
        )
    }
}

impl AuthorizedRequest {
    /// The parts the transport needs. Only `model_client.rs` calls this (a static test checks).
    pub(crate) fn into_transport(self) -> (SocketAddr, String, Bytes) {
        (self.target, self.endpoint_path, self.body)
    }
}

/// Why a disclosure-bearing request could not be prepared.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PrepareRefusal {
    /// Over the body limit: nothing was kept, and no exact length is known.
    TooLarge,
    /// Serialization failed for another reason.
    EncodeFailed,
}

impl PrepareRefusal {
    pub(crate) fn reason(self) -> &'static str {
        match self {
            Self::TooLarge => "request_too_large",
            Self::EncodeFailed => "request_not_encoded",
        }
    }
}

/// The history became disclosure-bearing: from the read `source`, `content_bytes` long, and
/// `transmissions` requests have been prepared (or refused) since.
#[derive(Debug)]
pub(crate) struct Bearing {
    source: ActionRef,
    content_bytes: u64,
    transmissions: u32,
}

/// The model-bound history of one session and whether it may carry the file text. Its messages
/// are private: before the text is in it they can be had with `plain`; after, only a prepared
/// request can carry them.
pub(crate) struct Conversation {
    messages: Vec<ChatMessage>,
    bearing: Option<Bearing>,
}

impl fmt::Debug for Conversation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Conversation({} messages, {} content bytes, bearing: {})",
            self.messages.len(),
            self.content_bytes(),
            self.bearing.is_some()
        )
    }
}

impl Conversation {
    /// The fixed first message and the operator's task.
    pub(crate) fn new(system: &str, task: &str) -> Self {
        Self {
            messages: vec![
                ChatMessage::new(Role::System, system),
                ChatMessage::new(Role::User, task),
            ],
            bearing: None,
        }
    }

    /// Bytes of all message contents (the existing `max_history_bytes` measure).
    pub(crate) fn content_bytes(&self) -> usize {
        self.messages
            .iter()
            .map(|message| message.content.len())
            .sum()
    }

    /// The model's reply and Assay's answer to it.
    pub(crate) fn push_exchange(&mut self, reply: String, answer: String) {
        self.messages.push(ChatMessage::new(Role::Assistant, reply));
        self.messages.push(ChatMessage::new(Role::User, answer));
    }

    /// The messages, for an ordinary request, **only while the history cannot carry file text**.
    /// `None` once it can: such a request must be prepared and authorized instead.
    pub(crate) fn plain(&self) -> Option<&[ChatMessage]> {
        match self.bearing {
            None => Some(&self.messages),
            Some(_) => None,
        }
    }

    pub(crate) fn bearing(&self) -> Option<&Bearing> {
        self.bearing.as_ref()
    }

    /// Adds the model's `read_file` reply and, as the answer to it, the framed text of the read
    /// `source` (`FileText::framed_for_model`). From here on the history is disclosure-bearing,
    /// for good. If the text contains `boundary`, nothing is added and the state is unchanged.
    pub(crate) fn enter_bearing(
        &mut self,
        reply: String,
        text: &FileText,
        source: &ActionRef,
        boundary: &str,
    ) -> Result<(), FramingCollision> {
        let framed = text.framed_for_model(boundary).ok_or(FramingCollision)?;
        self.enter_framed(reply, framed, source, text.len());
        Ok(())
    }

    /// The step after framing, kept apart so the unit tests below can give it a framed message
    /// directly (a `FileText` can be made only by a read).
    fn enter_framed(&mut self, reply: String, framed: String, source: &ActionRef, len: usize) {
        self.push_exchange(reply, framed);
        self.bearing = Some(Bearing {
            source: source.clone(),
            content_bytes: u64::try_from(len).unwrap_or(u64::MAX),
            transmissions: 0,
        });
    }

    /// The labels for request `turn` of `agent_id`, the next transmission that may carry the
    /// text, to `recipient`. Only in a disclosure-bearing history (otherwise `None`). Every call
    /// uses a new transmission number, whether the request is then prepared, refused or sent.
    pub(crate) fn next_transmission(
        &mut self,
        agent_id: &str,
        turn: u32,
        recipient: &RecipientBinding,
    ) -> Option<Carrying> {
        let bearing = self.bearing.as_mut()?;
        bearing.transmissions += 1;
        Some(Carrying::new(
            agent_id,
            turn,
            bearing.transmissions,
            &bearing.source,
            recipient,
            bearing.content_bytes,
        ))
    }

    /// Serializes the whole history once, for `carrying`, as the body the model `entry` names
    /// would get, at most `limit` bytes (inclusive). Nothing is cut: over the limit, no body is
    /// kept and the `Carrying` comes back for the deny record.
    pub(crate) fn prepare(
        &self,
        carrying: Carrying,
        entry: &ModelEntry,
        limit: usize,
    ) -> Result<PreparedRequest, Box<(Carrying, PrepareRefusal)>> {
        // Capped here too, so no caller inside the crate can go over the ceiling either.
        match encode_messages_within(entry, &self.messages, effective_request_limit(limit)) {
            Ok(body) => Ok(PreparedRequest {
                serial: NEXT_SERIAL.fetch_add(1, Ordering::Relaxed),
                carrying,
                body,
            }),
            Err(EncodeRefusal::TooLarge) => Err(Box::new((carrying, PrepareRefusal::TooLarge))),
            Err(EncodeRefusal::Failed) => Err(Box::new((carrying, PrepareRefusal::EncodeFailed))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn entry(address: &str, path: &str, model: &str) -> ModelEntry {
        ModelEntry {
            address: address.to_owned(),
            path: path.to_owned(),
            model: model.to_owned(),
        }
    }

    fn config(models: &[(&str, ModelEntry)]) -> Config {
        let mut map = BTreeMap::new();
        for (name, model) in models {
            map.insert(
                (*name).to_owned(),
                entry(&model.address, &model.path, &model.model),
            );
        }
        Config {
            audit_log: "unused".into(),
            models: map,
            source: None,
        }
    }

    fn one(address: &str, path: &str, model: &str) -> Config {
        config(&[("m", entry(address, path, model))])
    }

    #[test]
    fn a_grant_needs_the_session_model_an_allowed_address_and_plain_metadata() {
        let ok = one("127.0.0.1:9", "/v1/chat/completions", "llama3.2:latest");
        let grant = DisclosureGrant::for_session(&ok, "m", "m").unwrap();
        let recipient = grant.recipient();
        assert_eq!(recipient.name(), "m");
        assert_eq!(recipient.model(), "llama3.2:latest");
        assert_eq!(recipient.target(), "127.0.0.1:9".parse().unwrap());
        assert_eq!(recipient.endpoint_path(), "/v1/chat/completions");
        assert_eq!(
            DisclosureGrant::for_session(&ok, "m", "other").unwrap_err(),
            GrantRefusal::NotTheSessionModel
        );
        assert_eq!(
            DisclosureGrant::for_session(&ok, "other", "other").unwrap_err(),
            GrantRefusal::NotAllowed("unknown model")
        );
        let remote = one("10.0.0.1:9", "/v1/chat/completions", "x");
        assert_eq!(
            DisclosureGrant::for_session(&remote, "m", "m").unwrap_err(),
            GrantRefusal::NotAllowed("address is not loopback")
        );
        for path in [
            "/v1/chat?key=SECRET",
            "/v1/chat#frag",
            "/v1/%73ecret",
            "/user@host/v1",
            "/v1/chat completions",
            "/v1/\u{e9}",
            &format!("/{}", "a".repeat(256)),
        ] {
            assert_eq!(
                DisclosureGrant::for_session(&one("127.0.0.1:9", path, "x"), "m", "m").unwrap_err(),
                GrantRefusal::UnsafeEndpointPath,
                "{path}"
            );
        }
        for model in ["has space", "tab\t", "\u{e9}", &"a".repeat(257)] {
            assert_eq!(
                DisclosureGrant::for_session(&one("127.0.0.1:9", "/v1", model), "m", "m")
                    .unwrap_err(),
                GrantRefusal::UnsafeModelId,
                "{model:?}"
            );
        }
    }

    #[test]
    fn an_empty_recipient_name_is_refused_even_when_the_configuration_has_one() {
        // A configuration may have a model whose key is empty; `policy.rs` allows it (it checks
        // the address, not the name). It still cannot be a disclosure recipient.
        let empty = config(&[("", entry("127.0.0.1:9", "/v1/chat/completions", "x"))]);
        assert!(matches!(
            crate::policy::authorize(&empty, ""),
            Decision::Allow { .. }
        ));
        assert_eq!(
            DisclosureGrant::for_session(&empty, "", "").unwrap_err(),
            GrantRefusal::EmptyRecipient
        );
        // Positive control: the same entry under a non-empty name is granted.
        let named = config(&[("m", entry("127.0.0.1:9", "/v1/chat/completions", "x"))]);
        assert!(DisclosureGrant::for_session(&named, "m", "m").is_ok());
    }

    #[test]
    fn every_binding_field_is_checked() {
        let grant = DisclosureGrant::for_session(
            &one("127.0.0.1:9", "/v1/chat/completions", "llama"),
            "m",
            "m",
        )
        .unwrap();
        let recipient = grant.recipient();
        let target: SocketAddr = "127.0.0.1:9".parse().unwrap();
        let same = entry("127.0.0.1:9", "/v1/chat/completions", "llama");
        assert_eq!(recipient.check("m", target, &same), Ok(()));
        assert_eq!(
            recipient.check("n", target, &same),
            Err(RecipientMismatch::Name)
        );
        assert_eq!(
            recipient.check(
                "m",
                target,
                &entry("127.0.0.1:9", "/v1/chat/completions", "other")
            ),
            Err(RecipientMismatch::Model)
        );
        assert_eq!(
            recipient.check("m", "127.0.0.1:10".parse().unwrap(), &same),
            Err(RecipientMismatch::Target)
        );
        assert_eq!(
            recipient.check("m", target, &entry("127.0.0.1:9", "/v2/chat", "llama")),
            Err(RecipientMismatch::EndpointPath)
        );
        let reasons = [
            RecipientMismatch::Name,
            RecipientMismatch::Model,
            RecipientMismatch::Target,
            RecipientMismatch::EndpointPath,
        ]
        .map(RecipientMismatch::reason);
        assert_eq!(
            reasons,
            [
                "recipient_name_changed",
                "recipient_model_changed",
                "recipient_address_changed",
                "recipient_endpoint_changed"
            ]
        );
    }

    fn bearing_conversation(text: &str) -> (Conversation, ActionRef) {
        let mut conversation = Conversation::new("system", "task");
        assert!(conversation.plain().is_some());
        let source = ActionRef::new("s-0", 1);
        conversation.enter_framed(
            "{\"action\":\"read_file\",\"path\":\"a\"}".to_owned(),
            format!("framed: {text}"),
            &source,
            text.len(),
        );
        (conversation, source)
    }

    fn recipient() -> (RecipientBinding, ModelEntry) {
        let config = one("127.0.0.1:9", "/v1/chat/completions", "x");
        let grant = DisclosureGrant::for_session(&config, "m", "m").unwrap();
        (
            grant.recipient().clone(),
            entry("127.0.0.1:9", "/v1/chat/completions", "x"),
        )
    }

    fn prepare(
        conversation: &mut Conversation,
        turn: u32,
        recipient: &RecipientBinding,
        entry: &ModelEntry,
        limit: usize,
    ) -> Result<PreparedRequest, Box<(Carrying, PrepareRefusal)>> {
        let carrying = conversation
            .next_transmission("s-0", turn, recipient)
            .unwrap();
        conversation.prepare(carrying, entry, limit)
    }

    /// A receipt the real way: the allow appended and synced to an in-memory log.
    fn confirmed(prepared: &PreparedRequest) -> DisclosureReceipt {
        struct Memory;
        impl crate::audit::AuditSink for Memory {
            fn append(&mut self, _line: &[u8]) -> std::io::Result<()> {
                Ok(())
            }
            fn sync(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let mut log = crate::audit::AuditLog::from_sink(Box::new(Memory));
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime
            .block_on(async {
                tokio::time::timeout(
                    std::time::Duration::from_secs(10),
                    log.record_disclosure_allow(prepared, std::future::pending()),
                )
                .await
            })
            .unwrap()
            .unwrap()
    }

    #[test]
    fn once_bearing_the_plain_messages_are_gone_and_the_state_stays() {
        let (mut conversation, _) = bearing_conversation("SECRET");
        assert!(conversation.plain().is_none());
        conversation.push_exchange("reply".to_owned(), "answer".to_owned());
        assert!(conversation.plain().is_none());
        let shown = format!("{conversation:?}");
        assert!(!shown.contains("SECRET"), "{shown}");
        let (recipient, _) = recipient();
        let first = conversation
            .next_transmission("s-0", 2, &recipient)
            .unwrap();
        assert_eq!(first.transmission(), 1);
        assert_eq!(first.source_action_id(), "s-0-1:1");
        assert_eq!(first.content_bytes(), 6);
        assert_eq!(first.request_id(), "s-0-2");
        let second = conversation
            .next_transmission("s-0", 3, &recipient)
            .unwrap();
        assert_eq!(second.transmission(), 2);
        // A plain conversation has nothing to prepare.
        let mut plain = Conversation::new("s", "t");
        assert!(plain.next_transmission("s-0", 2, &recipient).is_none());
    }

    #[test]
    fn the_body_limit_is_exact_inclusive_and_nothing_is_cut() {
        let (recipient, entry) = recipient();
        let (mut conversation, _) = bearing_conversation("\u{1}\u{1}\"\\");
        let exact = prepare(&mut conversation, 2, &recipient, &entry, usize::MAX).unwrap();
        let length = exact.body.len();
        // Four characters of text become `\u0001\u0001\"\\` (16 bytes) in the body.
        assert!(
            std::str::from_utf8(&exact.body)
                .unwrap()
                .contains("\\u0001\\u0001\\\"\\\\")
        );
        let at = prepare(&mut conversation, 3, &recipient, &entry, length).unwrap();
        assert_eq!(at.body, exact.body);
        assert_eq!(at.body_bytes(), u64::try_from(length).unwrap());
        assert_eq!(at.carrying().transmission(), 2);
        let over = prepare(&mut conversation, 4, &recipient, &entry, length - 1).unwrap_err();
        assert_eq!(over.1, PrepareRefusal::TooLarge);
        assert_eq!(over.0.transmission(), 3);
        assert_eq!(over.0.request_id(), "s-0-4");
        assert_eq!(over.0.source_action_id(), "s-0-1:1");
        assert_eq!(PrepareRefusal::TooLarge.reason(), "request_too_large");
    }

    #[test]
    fn prepared_and_authorized_requests_debug_as_metadata_only() {
        let (recipient, entry) = recipient();
        let (mut conversation, _) = bearing_conversation("SECRET-TEXT");
        let prepared = prepare(&mut conversation, 2, &recipient, &entry, usize::MAX).unwrap();
        let shown = format!("{prepared:?}");
        assert!(!shown.contains("SECRET-TEXT"), "{shown}");
        assert!(shown.contains("body bytes"), "{shown}");
        let receipt = confirmed(&prepared);
        let shown = format!("{receipt:?}");
        assert!(!shown.contains("SECRET-TEXT"), "{shown}");
        let authorized = prepared.authorize(receipt).unwrap();
        let shown = format!("{authorized:?}");
        assert!(!shown.contains("SECRET-TEXT"), "{shown}");
    }

    #[test]
    fn a_receipt_authorizes_only_its_own_prepared_request_even_at_equal_length() {
        let (recipient, entry) = recipient();
        let (mut conversation, _) = bearing_conversation("AAAA");
        let first = prepare(&mut conversation, 2, &recipient, &entry, usize::MAX).unwrap();
        // The same history, so the same body and length: they differ only in their serial and
        // transmission number.
        let second = prepare(&mut conversation, 2, &recipient, &entry, usize::MAX).unwrap();
        assert_eq!(first.body, second.body);
        assert_ne!(first.serial(), second.serial());
        assert!(matches!(
            second.authorize(confirmed(&first)),
            Err(DisclosureBindingError)
        ));
        // Same body bytes, other content: still refused.
        let (mut other, _) = bearing_conversation("BBBB");
        let different = prepare(&mut other, 2, &recipient, &entry, usize::MAX).unwrap();
        assert_eq!(different.body.len(), first.body.len());
        assert_ne!(different.body, first.body);
        assert!(matches!(
            different.authorize(confirmed(&first)),
            Err(DisclosureBindingError)
        ));
        // A prepared request carrying the receipt's serial but for another request (not
        // possible in the program: serials are unique) is refused by the field check.
        let receipt = confirmed(&first);
        let impostor = PreparedRequest {
            serial: first.serial(),
            carrying: Carrying::new("s-0", 9, 1, &ActionRef::new("s-0", 1), &recipient, 4),
            body: first.body.clone(),
        };
        assert!(matches!(
            impostor.authorize(receipt),
            Err(DisclosureBindingError)
        ));
        // Its own receipt authorizes it, and the body is the very same buffer.
        let receipt = confirmed(&first);
        let pointer = first.body.as_ptr();
        let (target, path, body) = first.authorize(receipt).unwrap().into_transport();
        assert_eq!(target, recipient.target());
        assert_eq!(path, "/v1/chat/completions");
        assert_eq!(body.as_ptr(), pointer);
    }
}
