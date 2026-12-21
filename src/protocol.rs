//! The action protocol: how a model asks for something, and the strict parser for it.
//!
//! **This module only parses.** An `Action` is *a request the model made*, as data. Nothing
//! here decides whether it may happen: authorization (is this path inside the project? may
//! this program run?) belongs to later slices and is deliberately a different step, so a
//! parsed `Action` must never be read as "allowed". The types make that visible: there is
//! no `Authorized...` here, and the parser never looks at the file system.
//!
//! **The format.** A reply must be exactly one JSON object, optionally wrapped in a single
//! code fence (` ```json ` or ` ``` ` on its own line, closed by ` ``` ` on its own line),
//! with nothing before or after. Anything else is rejected, never guessed at:
//!
//! ```text
//! {"action":"list_files","path":"."}
//! {"action":"read_file","path":"src/calc.py"}
//! {"action":"write_file","path":"src/calc.py","content":"..."}
//! {"action":"run_command","argv":["python3","-m","unittest"]}
//! {"action":"finish","summary":"..."}
//! ```
//!
//! **What is rejected** (each with its own `ParseError`): text outside the object or fence,
//! incomplete JSON, trailing content (a second object, a second fence), an array or a
//! non-object, a **duplicate key at any nesting level** (plain `serde_json` keeps the last
//! one silently, which would let a model smuggle a value past a reader of the first), an
//! unknown action, a missing, unknown or wrongly typed field, and values over the limits
//! below. Limits are about shape only; what a path or program means is for later slices.

use serde::de::{self, Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Number, Value};
use std::fmt;

/// Longest reply (in bytes) that is parsed at all.
pub const MAX_REPLY_BYTES: usize = 64 * 1024;
/// Longest path, in bytes.
pub const MAX_PATH_BYTES: usize = 1024;
/// Largest number of arguments in a command, the program included.
pub const MAX_ARGV: usize = 32;
/// Longest single command argument, in bytes.
pub const MAX_ARG_BYTES: usize = 1024;
/// Longest `finish` summary, in bytes.
pub const MAX_SUMMARY_BYTES: usize = 4 * 1024;

/// One request from the model. Parsed, not authorized, not executed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Action {
    ListFiles { path: String },
    ReadFile { path: String },
    WriteFile { path: String, content: String },
    RunCommand { argv: Vec<String> },
    Finish { summary: String },
}

impl Action {
    /// The protocol name of the action; the only part of it that is ever echoed back to the
    /// model or into the audit log.
    pub fn kind(&self) -> &'static str {
        match self {
            Self::ListFiles { .. } => "list_files",
            Self::ReadFile { .. } => "read_file",
            Self::WriteFile { .. } => "write_file",
            Self::RunCommand { .. } => "run_command",
            Self::Finish { .. } => "finish",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParseError {
    /// The reply is longer than `MAX_REPLY_BYTES`.
    TooLong,
    /// Nothing but whitespace.
    Empty,
    /// Text outside the object or the single fence, or a malformed fence.
    NotOnlyOneObject(&'static str),
    /// Not valid JSON, or cut off, or something after the object.
    Json(String),
    /// The same key twice in one object, at any depth.
    DuplicateKey,
    /// Valid JSON, but not an object.
    NotAnObject,
    /// No `action` key, or it is not a string.
    NoAction,
    /// `action` names nothing in the protocol.
    UnknownAction,
    /// A required field is missing.
    MissingField(&'static str),
    /// A field this action does not have.
    UnknownField,
    /// A field has the wrong JSON type.
    WrongType(&'static str),
    /// A value breaks a shape limit (empty, too long, control characters, too many items).
    Limit(&'static str),
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooLong => write!(f, "the reply is longer than {MAX_REPLY_BYTES} bytes"),
            Self::Empty => f.write_str("the reply is empty"),
            Self::NotOnlyOneObject(why) => {
                write!(f, "the reply must be only one JSON object: {why}")
            }
            Self::Json(why) => write!(f, "the reply is not one complete JSON value: {why}"),
            Self::DuplicateKey => f.write_str("a key appears twice in an object"),
            Self::NotAnObject => f.write_str("the reply must be a JSON object"),
            Self::NoAction => f.write_str("the object has no string \"action\""),
            Self::UnknownAction => f.write_str("\"action\" is not one of the allowed actions"),
            Self::MissingField(name) => write!(f, "the field \"{name}\" is missing"),
            Self::UnknownField => f.write_str("the object has a field this action does not have"),
            Self::WrongType(name) => write!(f, "the field \"{name}\" has the wrong type"),
            Self::Limit(why) => write!(f, "a value is not allowed: {why}"),
        }
    }
}

/// The marker a duplicate key puts in the JSON error, so `parse_action` can tell it apart.
const DUPLICATE_MARK: &str = "assay-duplicate-key";

/// Parses one model reply into one `Action`. See the module comment for the rules.
pub fn parse_action(reply: &str) -> Result<Action, ParseError> {
    if reply.len() > MAX_REPLY_BYTES {
        return Err(ParseError::TooLong);
    }
    let text = reply.trim_matches(|c| matches!(c, ' ' | '\t' | '\r' | '\n'));
    if text.is_empty() {
        return Err(ParseError::Empty);
    }
    let json = if text.starts_with("```") {
        unfence(text)?
    } else {
        text
    };
    // `from_str` refuses anything after the first value ("trailing characters"), and cut-off
    // input ("EOF while parsing"); the strict value type refuses duplicate keys.
    let value = serde_json::from_str::<Strict>(json)
        .map_err(|error| {
            if error.to_string().contains(DUPLICATE_MARK) {
                ParseError::DuplicateKey
            } else {
                ParseError::Json(error.to_string())
            }
        })?
        .0;
    let Value::Object(mut object) = value else {
        return Err(ParseError::NotAnObject);
    };
    let action = match object.remove("action") {
        Some(Value::String(name)) => name,
        _ => return Err(ParseError::NoAction),
    };
    match action.as_str() {
        "list_files" => {
            let path = take_path(&mut object)?;
            done(object, Action::ListFiles { path })
        }
        "read_file" => {
            let path = take_path(&mut object)?;
            done(object, Action::ReadFile { path })
        }
        "write_file" => {
            let path = take_path(&mut object)?;
            let content = take_string(&mut object, "content")?;
            done(object, Action::WriteFile { path, content })
        }
        "run_command" => {
            let argv = take_argv(&mut object)?;
            done(object, Action::RunCommand { argv })
        }
        "finish" => {
            let summary = take_string(&mut object, "summary")?;
            if summary.len() > MAX_SUMMARY_BYTES {
                return Err(ParseError::Limit("summary is too long"));
            }
            done(object, Action::Finish { summary })
        }
        _ => Err(ParseError::UnknownAction),
    }
}

/// The action, but only if every field was used: a leftover field is an unknown field.
fn done(rest: Map<String, Value>, action: Action) -> Result<Action, ParseError> {
    if rest.is_empty() {
        Ok(action)
    } else {
        Err(ParseError::UnknownField)
    }
}

/// The inside of one fence: first line ` ``` ` or ` ```json `, last line ` ``` `, nothing
/// before or after, and no other fence line inside.
///
/// A *fence line* is a line that starts (after spaces or tabs) with three backticks. Three
/// backticks inside a JSON string are not one: a JSON string cannot hold a raw line break, so
/// its opening quote is always earlier on the same line. A value such as
/// `"content":"```"` is therefore kept, and a second fenced block is still refused.
fn unfence(text: &str) -> Result<&str, ParseError> {
    let (first, rest) = text
        .split_once('\n')
        .ok_or(ParseError::NotOnlyOneObject("the code fence is not closed"))?;
    if !matches!(first.trim_end_matches('\r'), "```" | "```json") {
        return Err(ParseError::NotOnlyOneObject(
            "the opening fence must be ``` or ```json on its own line",
        ));
    }
    let body = rest
        .trim_end_matches([' ', '\t', '\r', '\n'])
        .strip_suffix("```")
        .ok_or(ParseError::NotOnlyOneObject(
            "the closing fence must be ``` on its own line, with nothing after it",
        ))?;
    if !body.is_empty() && !body.ends_with('\n') {
        return Err(ParseError::NotOnlyOneObject(
            "the closing fence must be on its own line",
        ));
    }
    if body
        .lines()
        .any(|line| line.trim_start_matches([' ', '\t']).starts_with("```"))
    {
        return Err(ParseError::NotOnlyOneObject("more than one code fence"));
    }
    Ok(body)
}

fn take_string(object: &mut Map<String, Value>, name: &'static str) -> Result<String, ParseError> {
    match object.remove(name) {
        Some(Value::String(text)) => Ok(text),
        Some(_) => Err(ParseError::WrongType(name)),
        None => Err(ParseError::MissingField(name)),
    }
}

fn take_path(object: &mut Map<String, Value>) -> Result<String, ParseError> {
    let path = take_string(object, "path")?;
    if path.is_empty() {
        return Err(ParseError::Limit("path is empty"));
    }
    if path.len() > MAX_PATH_BYTES {
        return Err(ParseError::Limit("path is too long"));
    }
    if path.chars().any(char::is_control) {
        return Err(ParseError::Limit("path has control characters"));
    }
    Ok(path)
}

fn take_argv(object: &mut Map<String, Value>) -> Result<Vec<String>, ParseError> {
    let items = match object.remove("argv") {
        Some(Value::Array(items)) => items,
        Some(_) => return Err(ParseError::WrongType("argv")),
        None => return Err(ParseError::MissingField("argv")),
    };
    if items.is_empty() {
        return Err(ParseError::Limit("argv is empty"));
    }
    if items.len() > MAX_ARGV {
        return Err(ParseError::Limit("argv has too many items"));
    }
    let mut argv = Vec::with_capacity(items.len());
    for item in items {
        let Value::String(arg) = item else {
            return Err(ParseError::WrongType("argv"));
        };
        if arg.len() > MAX_ARG_BYTES {
            return Err(ParseError::Limit("an argument is too long"));
        }
        if arg.chars().any(|c| c == '\0') {
            return Err(ParseError::Limit("an argument has a NUL character"));
        }
        argv.push(arg);
    }
    if argv.first().is_some_and(String::is_empty) {
        return Err(ParseError::Limit("the program name is empty"));
    }
    Ok(argv)
}

/// A JSON value read with one extra rule: an object may not repeat a key.
struct Strict(Value);

impl<'de> Deserialize<'de> for Strict {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(StrictVisitor).map(Strict)
    }
}

struct StrictVisitor;

impl<'de> Visitor<'de> for StrictVisitor {
    type Value = Value;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a JSON value")
    }

    fn visit_bool<E: de::Error>(self, value: bool) -> Result<Value, E> {
        Ok(Value::Bool(value))
    }

    fn visit_i64<E: de::Error>(self, value: i64) -> Result<Value, E> {
        Ok(Value::Number(value.into()))
    }

    fn visit_u64<E: de::Error>(self, value: u64) -> Result<Value, E> {
        Ok(Value::Number(value.into()))
    }

    fn visit_f64<E: de::Error>(self, value: f64) -> Result<Value, E> {
        Number::from_f64(value)
            .map(Value::Number)
            .ok_or_else(|| E::custom("a number that is not finite"))
    }

    fn visit_str<E: de::Error>(self, value: &str) -> Result<Value, E> {
        Ok(Value::String(value.to_owned()))
    }

    fn visit_string<E: de::Error>(self, value: String) -> Result<Value, E> {
        Ok(Value::String(value))
    }

    fn visit_unit<E: de::Error>(self) -> Result<Value, E> {
        Ok(Value::Null)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Value, A::Error> {
        let mut items = Vec::new();
        while let Some(Strict(item)) = seq.next_element()? {
            items.push(item);
        }
        Ok(Value::Array(items))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Value, A::Error> {
        let mut object = Map::new();
        while let Some(key) = map.next_key::<String>()? {
            if object.contains_key(&key) {
                return Err(de::Error::custom(DUPLICATE_MARK));
            }
            let Strict(value) = map.next_value()?;
            object.insert(key, value);
        }
        Ok(Value::Object(object))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ok(reply: &str) -> Action {
        parse_action(reply).unwrap_or_else(|error| panic!("{reply:?} was rejected: {error}"))
    }

    fn err(reply: &str) -> ParseError {
        parse_action(reply).expect_err(reply)
    }

    #[test]
    fn every_action_parses() {
        assert_eq!(
            ok(r#"{"action":"list_files","path":"."}"#),
            Action::ListFiles { path: ".".into() }
        );
        assert_eq!(
            ok(r#"{"action":"read_file","path":"src/calc.py"}"#),
            Action::ReadFile {
                path: "src/calc.py".into()
            }
        );
        assert_eq!(
            ok(r#"{"action":"write_file","path":"a.txt","content":"line1\nline2"}"#),
            Action::WriteFile {
                path: "a.txt".into(),
                content: "line1\nline2".into()
            }
        );
        assert_eq!(
            ok(r#"{"action":"run_command","argv":["python3","-m","unittest"]}"#),
            Action::RunCommand {
                argv: vec!["python3".into(), "-m".into(), "unittest".into()]
            }
        );
        assert_eq!(
            ok(r#"{"action":"finish","summary":"done"}"#),
            Action::Finish {
                summary: "done".into()
            }
        );
    }

    #[test]
    fn kinds_are_the_protocol_names() {
        assert_eq!(ok(r#"{"action":"finish","summary":""}"#).kind(), "finish");
        assert_eq!(
            ok(r#"{"action":"list_files","path":"."}"#).kind(),
            "list_files"
        );
    }

    #[test]
    fn surrounding_whitespace_and_key_order_do_not_matter() {
        assert_eq!(
            ok("  \n{\"path\":\"x\",\"action\":\"read_file\"}\r\n\t"),
            Action::ReadFile { path: "x".into() }
        );
    }

    #[test]
    fn one_optional_code_fence_is_accepted() {
        let object = r#"{"action":"read_file","path":"x"}"#;
        let want = Action::ReadFile { path: "x".into() };
        assert_eq!(ok(&format!("```json\n{object}\n```")), want);
        assert_eq!(ok(&format!("```\n{object}\n```")), want);
        assert_eq!(ok(&format!("```json\r\n{object}\r\n```\r\n")), want);
        assert_eq!(ok(&format!("\n  ```json\n{object}\n```  \n")), want);
    }

    #[test]
    fn three_backticks_inside_a_json_string_are_content_not_a_fence() {
        // Codex Slice 2 Round 1: a valid action whose text holds ``` was refused when fenced.
        let object =
            r#"{"action":"write_file","path":"README.md","content":"```rust\nfn main() {}\n```"}"#;
        let want = Action::WriteFile {
            path: "README.md".into(),
            content: "```rust\nfn main() {}\n```".into(),
        };
        assert_eq!(ok(object), want);
        assert_eq!(ok(&format!("```json\n{object}\n```")), want);
        // Spread over lines, the string still starts with its quote on the same line.
        let spread = "```json\n{\n  \"action\": \"finish\",\n  \"summary\": \"``` done\"\n}\n```";
        assert_eq!(
            ok(spread),
            Action::Finish {
                summary: "``` done".into()
            }
        );
        // A line that does start with backticks is a fence, also when indented.
        for reply in [
            "```json\n{\"action\":\"finish\",\"summary\":\"\"}\n  ```\n```",
            "```json\n```\n{\"action\":\"finish\",\"summary\":\"\"}\n```",
            "```json\n{\"action\":\"finish\",\n\t```\n\"summary\":\"\"}\n```",
        ] {
            assert_eq!(
                err(reply),
                ParseError::NotOnlyOneObject("more than one code fence"),
                "{reply:?}"
            );
        }
    }

    #[test]
    fn text_around_the_object_or_the_fence_is_rejected() {
        let object = r#"{"action":"read_file","path":"x"}"#;
        for reply in [
            format!("Sure! {object}"),
            format!("{object} thanks"),
            format!("Here you go:\n```json\n{object}\n```"),
            format!("```json\n{object}\n```\nDone."),
            format!("```python\n{object}\n```"),
            format!("```json {object}```"),
            format!("```json\n{object}```"),
            format!("```json\n{object}\n"),
            "```".to_owned(),
        ] {
            assert!(parse_action(&reply).is_err(), "{reply:?}");
        }
    }

    #[test]
    fn two_actions_are_rejected_in_every_form() {
        let a = r#"{"action":"read_file","path":"x"}"#;
        let b = r#"{"action":"finish","summary":""}"#;
        assert!(matches!(err(&format!("{a}{b}")), ParseError::Json(_)));
        assert!(matches!(err(&format!("{a}\n{b}")), ParseError::Json(_)));
        assert!(matches!(
            err(&format!("[{a},{b}]")),
            ParseError::NotAnObject
        ));
        assert_eq!(
            err(&format!("```json\n{a}\n```\n```json\n{b}\n```")),
            ParseError::NotOnlyOneObject("more than one code fence")
        );
        assert!(
            err(&format!("```json\n{a}\n{b}\n```"))
                .to_string()
                .contains("one complete JSON")
        );
    }

    #[test]
    fn incomplete_or_trailing_json_is_rejected() {
        for reply in [
            r#"{"action":"read_file","path":"x""#,
            r#"{"action":"read_file","path":"x"#,
            r#"{"action":"read_file","#,
            "{",
            r#"{"action":"read_file","path":"x"}}"#,
            r#"{"action":"read_file","path":"x"},"#,
            r#"{"action":"read_file","path":"x"} x"#,
        ] {
            assert!(matches!(err(reply), ParseError::Json(_)), "{reply:?}");
        }
    }

    #[test]
    fn a_repeated_key_is_rejected_at_every_level() {
        assert_eq!(
            err(r#"{"action":"read_file","path":"a","path":"b"}"#),
            ParseError::DuplicateKey
        );
        assert_eq!(
            err(r#"{"action":"finish","action":"read_file","summary":""}"#),
            ParseError::DuplicateKey
        );
        // Inside values that are not part of any action: still a duplicate, found before
        // the unknown field would be.
        assert_eq!(
            err(r#"{"action":"finish","summary":"x","extra":{"a":1,"a":2}}"#),
            ParseError::DuplicateKey
        );
        assert_eq!(
            err(r#"{"action":"finish","summary":"x","extra":[{"deep":{"k":1,"k":1}}]}"#),
            ParseError::DuplicateKey
        );
        // The same key in two different objects is fine (then judged as an unknown field).
        assert_eq!(
            err(r#"{"action":"finish","summary":"x","extra":{"a":1},"other":{"a":2}}"#),
            ParseError::UnknownField
        );
    }

    #[test]
    fn a_key_spelled_with_an_escape_is_the_same_key() {
        // "\u0073ummary" is "summary" once decoded: still a repeat.
        assert_eq!(
            err(r#"{"action":"finish","summary":"x","\u0073ummary":"y"}"#),
            ParseError::DuplicateKey
        );
        assert_eq!(
            err(r#"{"\u0061ction":"finish","action":"finish","summary":""}"#),
            ParseError::DuplicateKey
        );
    }

    #[test]
    fn unknown_missing_and_wrongly_typed_fields_are_rejected() {
        assert_eq!(
            err(r#"{"action":"read_file","path":"x","mode":"r"}"#),
            ParseError::UnknownField
        );
        assert_eq!(
            err(r#"{"action":"read_file"}"#),
            ParseError::MissingField("path")
        );
        assert_eq!(
            err(r#"{"action":"write_file","path":"x"}"#),
            ParseError::MissingField("content")
        );
        assert_eq!(
            err(r#"{"action":"read_file","path":1}"#),
            ParseError::WrongType("path")
        );
        assert_eq!(
            err(r#"{"action":"run_command","argv":"ls"}"#),
            ParseError::WrongType("argv")
        );
        assert_eq!(
            err(r#"{"action":"run_command","argv":["ls",1]}"#),
            ParseError::WrongType("argv")
        );
        assert_eq!(
            err(r#"{"action":"run_command"}"#),
            ParseError::MissingField("argv")
        );
        assert_eq!(
            err(r#"{"action":"run_command","argv":["ls"],"cwd":"."}"#),
            ParseError::UnknownField
        );
        assert_eq!(
            err(r#"{"action":"finish"}"#),
            ParseError::MissingField("summary")
        );
        assert_eq!(err(r#"{"path":"x"}"#), ParseError::NoAction);
        assert_eq!(err(r#"{"action":1}"#), ParseError::NoAction);
        assert_eq!(
            err(r#"{"action":"delete_everything"}"#),
            ParseError::UnknownAction
        );
        assert_eq!(
            err(r#"{"action":"READ_FILE","path":"x"}"#),
            ParseError::UnknownAction
        );
    }

    #[test]
    fn only_objects_are_accepted() {
        for reply in ["[]", "\"read_file\"", "42", "null", "true"] {
            assert_eq!(err(reply), ParseError::NotAnObject, "{reply}");
        }
        assert_eq!(err(""), ParseError::Empty);
        assert_eq!(err("  \n\t "), ParseError::Empty);
    }

    #[test]
    fn shape_limits_are_enforced_at_their_edges() {
        let path = |len: usize| format!(r#"{{"action":"read_file","path":"{}"}}"#, "a".repeat(len));
        assert!(parse_action(&path(MAX_PATH_BYTES)).is_ok());
        assert!(matches!(
            err(&path(MAX_PATH_BYTES + 1)),
            ParseError::Limit(_)
        ));
        assert!(matches!(
            err(r#"{"action":"read_file","path":""}"#),
            ParseError::Limit(_)
        ));
        assert!(matches!(
            err(r#"{"action":"read_file","path":"a\nb"}"#),
            ParseError::Limit(_)
        ));
        assert!(matches!(
            err(r#"{"action":"read_file","path":"a\u001bb"}"#),
            ParseError::Limit(_)
        ));

        let argv = |count: usize| {
            let items: Vec<String> = (0..count).map(|_| "\"a\"".to_owned()).collect();
            format!(r#"{{"action":"run_command","argv":[{}]}}"#, items.join(","))
        };
        assert!(parse_action(&argv(MAX_ARGV)).is_ok());
        assert!(matches!(err(&argv(MAX_ARGV + 1)), ParseError::Limit(_)));
        assert!(matches!(err(&argv(0)), ParseError::Limit(_)));
        let long_arg = format!(
            r#"{{"action":"run_command","argv":["{}"]}}"#,
            "a".repeat(MAX_ARG_BYTES + 1)
        );
        assert!(matches!(err(&long_arg), ParseError::Limit(_)));
        assert!(matches!(
            err(r#"{"action":"run_command","argv":[""]}"#),
            ParseError::Limit(_)
        ));
        assert!(matches!(
            err(r#"{"action":"run_command","argv":["a\u0000b"]}"#),
            ParseError::Limit(_)
        ));

        let summary =
            |len: usize| format!(r#"{{"action":"finish","summary":"{}"}}"#, "s".repeat(len));
        assert!(parse_action(&summary(MAX_SUMMARY_BYTES)).is_ok());
        assert!(matches!(
            err(&summary(MAX_SUMMARY_BYTES + 1)),
            ParseError::Limit(_)
        ));
    }

    #[test]
    fn content_may_hold_anything_a_file_can() {
        // Newlines, quotes, tabs, control characters and non-ASCII are file content, not
        // protocol: the parser keeps them exactly.
        let reply =
            r#"{"action":"write_file","path":"f","content":"a\tb\u001b\"q\"\n\u00e9\u202e"}"#;
        assert_eq!(
            ok(reply),
            Action::WriteFile {
                path: "f".into(),
                content: "a\tb\u{1b}\"q\"\n\u{e9}\u{202e}".into()
            }
        );
    }

    #[test]
    fn replies_over_the_size_limit_are_rejected_before_parsing() {
        let reply = format!(
            r#"{{"action":"finish","summary":"{}"}}"#,
            " ".repeat(MAX_REPLY_BYTES)
        );
        assert_eq!(err(&reply), ParseError::TooLong);
    }

    #[test]
    fn deeply_nested_input_is_an_error_not_a_crash() {
        let reply = format!("{}{}", "[".repeat(10_000), "]".repeat(10_000));
        assert!(matches!(err(&reply), ParseError::Json(_)));
        let reply = format!(
            r#"{{"action":"finish","summary":"x","e":{}1{}}}"#,
            "[".repeat(5_000),
            "]".repeat(5_000)
        );
        assert!(parse_action(&reply).is_err());
    }

    #[test]
    fn error_messages_never_repeat_the_models_text() {
        // They go back to the model and onto a terminal, so they describe the problem
        // without quoting the offending text (the JSON error is the one exception, and it
        // quotes only parser positions).
        let secret = "ZZZ-model-chosen-text";
        for reply in [
            format!(r#"{{"action":"{secret}"}}"#),
            format!(r#"{{"action":"finish","summary":"x","{secret}":1}}"#),
            format!(r#"{{"action":"read_file","path":"x","{secret}":1,"{secret}":2}}"#),
        ] {
            let message = err(&reply).to_string();
            assert!(!message.contains(secret), "{message}");
        }
    }

    #[test]
    fn malformed_json_diagnostics_never_repeat_the_models_text() {
        // Codex Slice 2 Round 1: the JSON error is the one message built by another library,
        // so every kind of syntax error is tried with a sentinel in the text near the fault.
        let secret = "SENTINEL-7c1e-malformed";
        let replies = [
            format!(r#"{{"action":"finish","summary":"{secret}"#),
            format!(r#"{{"action":"finish","summary":"{secret}"}} {secret}"#),
            format!(r#"{{"action":"finish","{secret}" 1}}"#),
            format!(r#"{{"action":"finish","summary":{secret}}}"#),
            format!(r#"{{"action":"finish","summary":"{secret}\q"}}"#),
            format!(r#"{{"action":"finish","summary":"{secret}\ud800"}}"#),
            format!("{{\"action\":\"finish\",\"summary\":\"{secret}\u{1}\"}}"),
            format!(r#"{{"action":"finish","n":1e999999,"summary":"{secret}"}}"#),
            format!(r#"{{"action":"finish","summary":"x"}}{{"{secret}":1}}"#),
            format!(r#"{{"action":"finish",,"summary":"{secret}"}}"#),
            format!("```json\n{{\"{secret}\"\n```"),
        ];
        for reply in &replies {
            let error = err(reply);
            assert!(matches!(error, ParseError::Json(_)), "{reply:?}: {error:?}");
            let message = error.to_string();
            assert!(!message.contains(secret), "{reply:?}: {message}");
            assert!(!message.contains("SENTINEL"), "{reply:?}: {message}");
        }
    }
}
